from http.client import IncompleteRead
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch
from urllib.error import HTTPError, URLError

from foresight_science import verifier as g
from foresight_science.cli import generation_options, parser
from foresight_science.dataset import MANIFEST, REFS, download, task_ids
from foresight_science.metrics import efficiency, quality, score, summarize
from foresight_science.grader import grade
from foresight_science.providers import _retry_delay, generate, parse, request_parts


class Tests(unittest.TestCase):
    def test_blocking_wait_uses_exit_timestamp(self):
        proc = Mock()
        proc.wait.return_value = 0
        with patch.object(g.time, "perf_counter", side_effect=lambda: (
                1.4 if g.threading.current_thread() is g.threading.main_thread() else 1.28)):
            self.assertEqual(g.wait_for_exit(proc, 0, 5), (0, 1.28))
        proc.wait.assert_called_once_with()

    def test_real_subprocess_wait_and_deadline(self):
        for delay, limit, expected in ((0, 10., 0), (10, .2, None)):
            with self.subTest(delay=delay):
                start = time.perf_counter()
                with subprocess.Popen([sys.executable, "-I", "-c", f"import time; time.sleep({delay})"],
                                      start_new_session=os.name == "posix") as proc:
                    if os.name == "nt":
                        with (patch.object(g.os, "killpg", create=True,
                                           side_effect=lambda pid, sig: proc.kill()),
                              patch.object(g.signal, "SIGKILL", 9, create=True)):
                            rc, wall = g.wait_for_exit(proc, start, limit)
                    else:
                        rc, wall = g.wait_for_exit(proc, start, limit)
                    self.assertIsNotNone(proc.poll())
                    self.assertEqual(rc, expected)
                    self.assertEqual(wall >= limit, expected is None)

    def test_cleanup_failure_aborts_before_second_study(self):
        spec = dict(task_id="test", cases=["A", "B"], t_ref_s=1., timeout_sec=25.)
        failed = dict(status="cleanup_failed", all_processes_reaped=False)
        with (patch("builtins.open", return_value=io.StringIO(json.dumps(spec))),
              patch.object(g, "lock_down"), patch.object(g, "details", {"cases": {}}),
              patch.object(g, "read_submission", return_value=(b"code", None)),
              patch.object(g, "run_case", return_value=(failed, None)) as run,
              patch.object(g, "grade_case") as grade):
            with self.assertRaisesRegex(RuntimeError, "process cleanup"):
                g.main()
            run.assert_called_once()
            grade.assert_not_called()

    def test_reap_adopted_children(self):
        with (patch.object(g, "uid_pids", side_effect=[[101, 102], []]),
              patch.object(g.os, "waitpid", side_effect=[(101, 0), ChildProcessError()]),
              patch.object(g.os, "WNOHANG", 1, create=True),
              patch.object(g.signal, "SIGKILL", 9, create=True),
              patch.object(g.os, "kill") as kill, patch.object(g.time, "sleep")):
            self.assertTrue(g.kill_uid(61000))
            kill.assert_called_once_with(102, 9)

    def test_thread_limits(self):
        keys = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
        dockerfile = (Path(__file__).resolve().parents[1] / "docker/Dockerfile").read_text(encoding="utf-8")
        for key in keys:
            self.assertIn(key + "=2", dockerfile)
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(g, "RUN_ROOT", tmp), patch.object(g, "CASES_DIR", tmp),
              patch.dict("sys.modules", resource=Mock()),
              patch.object(g.os, "chown", create=True), patch.object(g.os, "chmod"),
              patch.object(g, "kill_uid", return_value=True), patch.object(g, "purge_shm"),
              patch.object(g.subprocess, "Popen") as popen,
              patch.dict(os.environ, {key: "99" for key in keys})):
            (Path(tmp) / "A.npz").write_bytes(b"input")
            popen.return_value.wait.return_value = 1
            g.run_case("A", 0, b"pass", 10)
            env = popen.call_args.kwargs["env"]
            self.assertEqual({key: env[key] for key in keys}, dict.fromkeys(keys, "2"))

    def test_transient_retries(self):
        def http_error(code, headers=None):
            return HTTPError("https://example.org", code, "failure", headers, None)

        reply = dict(model="mock", choices=[dict(message=dict(content="pass"), finish_reason="stop")])
        for errors, sleeps in (([http_error(429, {"Retry-After": "0"}), http_error(503)], [0, 4]),
                               ([URLError("connection"), TimeoutError(), OSError()], [2, 4, 8]),
                               ([IncompleteRead(b"{")], [2])):
            with (self.subTest(errors=errors), patch.dict(os.environ, {"OPENAI_API_KEY": "dummy"}, clear=True),
                  patch("foresight_science.providers.build_opener") as opener,
                  patch("foresight_science.providers.time.sleep") as sleep):
                send = opener.return_value.open
                response = send.return_value
                response.__enter__.return_value.read.return_value = json.dumps(reply)
                send.side_effect = [*errors, response]
                code, meta = generate("openai", "mock", "task", 256, None, 10, retries=3)
                self.assertEqual(code, b"pass")
                self.assertEqual(meta["returned_model"], "mock")
                self.assertEqual(send.call_count, len(errors) + 1)
                self.assertEqual(sleep.call_args_list, [call(delay) for delay in sleeps])
        with (patch.dict(os.environ, {"OPENAI_API_KEY": "dummy"}, clear=True),
              patch("foresight_science.providers.build_opener") as opener,
              patch("foresight_science.providers.time.sleep") as sleep):
            send = opener.return_value.open
            send.return_value.__enter__.return_value.read.side_effect = [
                IncompleteRead(b"{"), json.dumps(reply)
            ]
            code, meta = generate("openai", "mock", "task", 256, None, 10, retries=1)
            self.assertEqual(code, b"pass")
            self.assertEqual(meta["returned_model"], "mock")
            self.assertEqual(send.call_count, 2)
            sleep.assert_called_once_with(2)

    def test_retry_failure_policies(self):
        for status, expected_calls in ((503, 3), (400, 1), (401, 1), (403, 1), (404, 1), (422, 1)):
            with (self.subTest(status=status), patch.dict(os.environ, {"OPENAI_API_KEY": "dummy"}, clear=True),
                  patch("foresight_science.providers.build_opener") as opener,
                  patch("foresight_science.providers.time.sleep") as sleep):
                send = opener.return_value.open
                send.side_effect = HTTPError("https://example.org", status, "failure", None, None)
                with self.assertRaisesRegex(RuntimeError, f"Model endpoint returned HTTP {status}"):
                    generate("openai", "mock", "task", 256, None, 10, retries=2)
                self.assertEqual(send.call_count, expected_calls)
                self.assertEqual(sleep.call_count, expected_calls - 1)
        for body, message in ((json.dumps({"error": {"message": "failure"}}), "Provider returned an API error"),
                              ("not json", "Unexpected model response format")):
            with (patch.dict(os.environ, {"OPENAI_API_KEY": "dummy"}, clear=True),
                  patch("foresight_science.providers.build_opener") as opener,
                  patch("foresight_science.providers.time.sleep") as sleep):
                send = opener.return_value.open
                send.return_value.__enter__.return_value.read.return_value = body
                with self.assertRaisesRegex(RuntimeError, message):
                    generate("openai", "mock", "task", 256, None, 10, retries=3)
                send.assert_called_once()
                sleep.assert_not_called()

    def test_retry_delays_and_validation(self):
        self.assertEqual(_retry_delay(10000, 2), 60)
        self.assertEqual(_retry_delay(10000, 0), 0)
        for header, expected in (("10000", 60), ("nan", 4), ("inf", 4), ("-1", 4), ("invalid", 4)):
            with HTTPError("https://example.org", 429, "failure", {"Retry-After": header}, None) as exc:
                self.assertEqual(_retry_delay(1, 2, exc), expected)
        for key, values in (("retries", (-1, True, 1.5, "2")),
                            ("retry_backoff", (-1, True, math.nan, math.inf, "2", 10**400))):
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    generate("openai", "mock", "task", 256, None, 10, **{key: value})
        for value in ("-1", "nan", "inf"):
            args = parser().parse_args(["evaluate", "--model", "mock", "--retry-backoff", value])
            with self.assertRaises(ValueError):
                generation_options(args)
        args = parser().parse_args(["evaluate", "--model", "mock"])
        generation_options(args)
        self.assertEqual((args.retries, args.retry_backoff), (3, 2.0))
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "settings.toml"
            for entry in ("retries=true", "retries=-1", "retries=1.5", "retry_backoff=inf", "retry_backoff=true"):
                config.write_text('model="mock"\n' + entry, encoding="utf-8")
                with self.assertRaises(ValueError):
                    generation_options(parser().parse_args(["evaluate", "--config", str(config)]))

    def test_catalog(self):
        self.assertEqual(len(task_ids()), 50)
        self.assertEqual(len(MANIFEST["bundles"]["evaluation"]["files"]), 350)
        self.assertTrue(all(math.isfinite(s) and s > 0 for s in REFS.values()))
        with self.assertRaises(ValueError):
            task_ids("../foo")

    def test_reject_corrupt_archive(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder / MANIFEST["bundles"]["evaluation"]["filename"]).write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "checksum"):
                download(folder / "target", root)
            self.assertFalse(list((folder / "target").iterdir()))

    def test_cli(self):
        commands = ["download", "verify", "grade", "evaluate", "oracle"]
        self.assertEqual(set(parser()._subparsers._group_actions[0].choices), set(commands))

    def test_quality(self):
        def case(r):
            return {"returncode": 0, "components": {"k": {"worst_ratio": r}}}
        self.assertEqual(quality([case(.3), case(1)]), 1)
        self.assertEqual(quality([case(.1), case(3)]), round(math.exp(-1), 4))
        self.assertEqual(quality([case(1), {"status": "timeout"}]), 0)
        self.assertEqual(efficiency(True, 241, 3), .7)
        self.assertEqual(efficiency(False, 0, 3), 0)
        self.assertEqual(efficiency(True, 1, 2), 1)

    def test_cases(self):
        for ref in (0.5, 51.0):
            limit = 25 * ref
            spec = dict(task_id="test", cases=["A", "B"], t_ref_s=ref,
                        timeout_sec=limit, tol={}, shapes={})
            late = math.nextafter(limit, math.inf)
            for a, b, failed in [(limit, limit, None), (late, 1, "A"), (1, late, "B")]:
                results = [({"status": "executed", "wall_s": w, "all_processes_reaped": True},
                            b"answer") for w in (a, b)]
                with (patch("builtins.open", return_value=io.StringIO(json.dumps(spec))),
                      patch.object(g, "lock_down"),
                      patch.object(g, "details", {"cases": {}}),
                      patch.object(g, "read_submission", return_value=(b"code", None)),
                      patch.object(g, "run_case", side_effect=results) as run,
                      patch.object(g, "grade_case", return_value=(True, {})),
                      patch.object(g, "write_result") as finish):
                    g.main()
                    self.assertEqual([c.args[-1] for c in run.call_args_list], [limit, limit])
                    finish.assert_called_once_with(0.0 if failed else 1.0)
                    if failed:
                        self.assertEqual(g.details["cases"][failed]["status"], "timeout")

    def test_invalid_reference(self):
        for ref in (0, None, True, -1, math.inf, math.nan, 2.0):
            with self.assertRaises(ValueError):
                g.study_limit(dict(t_ref_s=ref, timeout_sec=1))
        with self.assertRaises(RuntimeError):
            score(dict(status="grader_error"), 1)

    def test_config(self):
        with tempfile.TemporaryDirectory() as base:
            p = Path(base) / "settings.toml"
            p.write_text('workers=2\nprovider="gemini"\nmodel="test"')
            args = parser().parse_args(["evaluate", "--config", str(p), "--workers", "3"])
            generation_options(args)
            self.assertEqual((args.workers, args.model, args.provider), (3, "test", "gemini"))

    def test_transport(self):
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "http://example.org"}, clear=True):
            with self.assertRaises(ValueError):
                request_parts("openai", "test", "x", 3)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "dummy"}, clear=True):
            url, head, body = request_parts("responses", "test", "example", 10, "high")
            self.assertEqual(body["reasoning"], {"effort": "high"})
            self.assertNotIn("dummy", json.dumps(body))
            self.assertNotIn("tools", body)
        with self.assertRaises(RuntimeError):
            parse("responses", {"status": "failed"})
        code, _ = parse("gemini", {"candidates": [{"content": {"parts": [
            {"thought": True, "text": "private"}, {"text": "print(1)"}]}, "finishReason": "STOP"}]})
        self.assertEqual(code, b"print(1)")
        code, _ = parse("openai", {"choices": [{"message": {"content": "```python\nprint(7)\n```"}, "finish_reason": "stop"}]})
        self.assertEqual(code, b"print(7)")

    def test_unfinished_and_conflicting_statuses(self):
        for text in ("", "print(1)"):
            choice = {"message": {"content": text}, "finish_reason": "stop"}
            for provider, data in (
                ("openai", {"choices": [dict(choice, finish_reason="in_progress")]}),
                ("openai", {"choices": [dict(choice, finish_reason=None)]}),
                ("openai", {"status": "cancelled", "choices": [choice]}),
                ("responses", {"status": "completed", "output": [
                    {"type": "message", "status": "in_progress",
                     "content": [{"type": "output_text", "text": text}]}]}),
                ("anthropic", {"stop_reason": "unknown_status",
                               "content": [{"type": "text", "text": text}]}),
                ("gemini", {"candidates": [{"finishReason": "UNRECOGNIZED",
                                            "content": {"parts": [{"text": text}]}}]}),
            ):
                with self.subTest(provider=provider, data=data), self.assertRaises(RuntimeError):
                    parse(provider, data)

    def test_response_roles(self):
        for route, reply in [
            ("openai", {"choices": [{"message": {"role": "user", "content": "print(1)"},
                                     "finish_reason": "stop"}]}),
            ("responses", {"status": "completed", "output": [
                {"type": "message", "role": "user",
                 "content": [{"type": "output_text", "text": "pass"}]}]}),
            ("anthropic", {"role": "user", "stop_reason": "end_turn",
                           "content": [{"type": "text", "text": "pass"}]}),
            ("gemini", {"candidates": [{"finishReason": "STOP", "content": {
                "role": "user", "parts": [{"text": "pass"}]}}]}),
        ]:
            with self.subTest(route=route), self.assertRaises(RuntimeError):
                parse(route, reply)

    def test_empty_provider_answers(self):
        fixtures = {
            "openai": {"choices": [{"message": {"content": None}, "finish_reason": "length"}],
                       "usage": {"completion_tokens": 64000}},
            "responses": {"status": "incomplete", "error": None, "output": [{"type": "reasoning"}],
                          "incomplete_details": {"reason": "max_output_tokens"}},
            "anthropic": {"content": [{"type": "thinking"}], "stop_reason": "max_tokens"},
            "gemini": {"candidates": [{"content": {"parts": [{"text": "hidden", "thought": True}]},
                                       "finishReason": "MAX_TOKENS"}]},
        }
        for provider, response in fixtures.items():
            with self.subTest(provider=provider):
                code, meta = parse(provider, response)
                self.assertEqual(code, b"")
                if provider == "openai":
                    self.assertEqual(meta["usage"]["completion_tokens"], 64000)
                result = score({"status": "submission is empty", "reward": 0, "cases": {}}, 1, finish=meta["finish"])
                self.assertEqual(result, dict(outcome="generation_failure",
                                 reason="output_budget_exhausted", q=0, eap=0, wall_s=[]))

    def test_generation_denominator(self):
        empty = {"status": "submission is empty", "reward": 0, "cases": {}}
        for text in ["   \n", "```python\n```", "```py\r\n  \r\n```"]:
            code, meta = parse("openai", {"choices": [
                {"finish_reason": "stop", "message": {"content": text}}]})
            self.assertFalse(code.strip())
            blank = score(empty, 1, finish=meta["finish"])
            self.assertEqual(blank["reason"], "empty_submission")
        limited = score(empty, 1, finish="length")
        valid = {"status": "executed", "wall_s": .25, "returncode": 0,
                 "passed": True, "components": {"x": dict(passed=True, count=1, failures=0, worst_ratio=0)}}
        details = dict(status="graded", reward=1, cases={"A": valid, "B": valid})
        passed = score(details, 1, finish="length")
        self.assertEqual(passed["outcome"], "passed")
        summary = summarize([limited, blank, passed])
        self.assertEqual(summary["pass_at_1"], 1/3)
        self.assertEqual((summary["mean_q"], summary["eap"]), (.3333, .3333))
        self.assertEqual(summary["outcomes"], {"passed": 1, "generation_failure": 2})
        self.assertEqual(summary["generation_failure_reasons"],
                         {"output_budget_exhausted": 1, "empty_submission": 1})
        broken = dict(status="program_error", returncode=1, wall_s=.1, passed=False)
        details.update(reward=0, cases={"A": broken, "B": broken})
        self.assertEqual(score(details, 1, finish="length")["outcome"], "program_error")

    def test_empty_verdict_requires_empty_submission(self):
        task = "fs-19"
        details = dict(status="submission is empty", task_id=task, cases={}, reward=0, cases_required=["A", "B"],
                       timeout_sec=25*REFS[task], t_ref_s=REFS[task])

        def fake_docker(*args, **kwargs):
            if args[0] == "cp" and args[1].endswith(":/logs/verifier/details.json"):
                Path(args[2]).write_text(json.dumps(details), encoding="utf-8")
        with (patch("foresight_science.grader.docker", side_effect=fake_docker),
              patch("foresight_science.grader.read_file", return_value=b'{"shapes":{"x":[1]}}')):
            with self.assertRaisesRegex(RuntimeError, "frozen program"):
                grade(None, task, b"print(1)", "mock")
            self.assertEqual(grade(None, task, b"", "mock", finish="length")["reason"],
                             "output_budget_exhausted")

            details["task_id"] = "fs-20"
            with self.assertRaisesRegex(RuntimeError, "task ID mismatch"):
                grade(None, task, b"", "mock")
            details.pop("task_id")
            with self.assertRaisesRegex(RuntimeError, "task ID mismatch"):
                grade(None, task, b"", "mock")
            good = dict(status="executed", wall_s=0.1, returncode=0, passed=True, all_processes_reaped=True,
                        components={"x": dict(passed=True, worst_ratio=0, failures=0, count=1)})
            details.update(task_id=task, status="graded", cases={"A": good, "B": good},
                           submission_bytes=8, suite_wall_s=.2)
            with self.assertRaisesRegex(RuntimeError, "reward disagrees"):
                grade(None, task, b"print(1)", "mock")
            details["reward"] = 1
            self.assertEqual(grade(None, task, b"print(1)", "mock")["outcome"], "passed")

    def test_explicit_api_error_with_or_without_partial_text(self):
        for content in (None, "print(1)"):
            for fields in ({"finish_reason": "ERROR"}, {"finish_reason": "stop", "error": {"code": 503}}):
                with self.subTest(content=content, fields=fields), self.assertRaisesRegex(RuntimeError, "API error"):
                    parse("openai", {"choices": [{"message": {"content": content}, **fields}]})
        for route, reply in (
            ("anthropic", {"type": "error", "content": []}),
            ("responses", {"status": "failed", "output": []}),
            ("gemini", {"candidates": [{"finishReason": "ERROR"}]}),
        ):
            with self.subTest(route=route), self.assertRaisesRegex(RuntimeError, "API error"):
                parse(route, reply)

    def test_nested_errors_override_partial_answers(self):
        error = {"error": {"message": "private provider details"}}
        partial = {"type": "output_text", "text": "print(1)"}
        message = {"type": "message", "content": [partial]}
        for route, reply in (
            ("responses", {"status": "completed", "output": [dict(message, status="failed")]}),
            ("responses", {"status": "completed", "output": [message, {"type": "error"}]}),
            ("responses", {"status": "completed", "output": [dict(message, content=[partial, error])]}),
            ("anthropic", {"content": [{"type": "text", "text": "print(1)"}, {"type": "error"}]}),
            ("anthropic", {"content": [dict(error, type="text", text="partial")]}),
            ("gemini", {"candidates": [{"content": {"parts": [{"text": "partial"}, error]}}]}),
            ("openai", {"choices": [{"message": {"content": [error]}}]}),
        ):
            with self.subTest(route=route, reply=reply):
                with self.assertRaisesRegex(RuntimeError, "API error") as exc:
                    parse(route, reply)
                self.assertNotIn("private provider details", str(exc.exception))

    def test_valid_incomplete_response_and_error_words(self):
        for content, expected in (([], b""), ([{"type": "output_text", "text": "error = 3"}],
                                              b"error = 3")):
            code, meta = parse("responses", {
                "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
                "output": [{"type": "reasoning"}, {"type": "message", "content": content}],
            })
            self.assertEqual(code, expected)
            self.assertEqual(meta["finish"], "max_output_tokens")

    def test_budget_without_final_text(self):
        for message in ({"role": "assistant"}, {"reasoning_content": "unfinished"}, {"content": None}):
            code, meta = parse("openai", {"choices": [{"message": message, "finish_reason": "length"}]})
            self.assertEqual((code, meta["finish"]), (b"", "length"))
        with self.assertRaises(RuntimeError):
            parse("openai", {"choices": [{"message": {"content": 1}, "finish_reason": "length"}]})

    def test_final_message_selection(self):
        def message(phase, text):
            return dict(type="message", phase=phase, role="assistant",
                        content=[dict(type="output_text", text=text)])
        note = message("commentary", "working")
        final = message("final_answer", "print(1)")
        code, _ = parse("responses", dict(status="completed", output=[note, final]))
        self.assertEqual(code, b"print(1)")
        for items in ([note], [final, final], [final, note], [dict(note, phase=None), final],
                      [dict(note, error={"message": "failed"}), final],
                      [dict(note, phase=None), dict(final, phase=None)]):
            with self.assertRaises(RuntimeError):
                parse("responses", dict(status="completed", output=items))
        code, meta = parse("responses", dict(status="incomplete", output=[note],
                           incomplete_details={"reason": "max_output_tokens"}))
        self.assertEqual((code, meta["finish"]), (b"", "max_output_tokens"))

    def test_malformed_answers_are_not_empty_submissions(self):
        for route, reply in [
            ("openai", {"choices": [{"message": {}, "finish_reason": "stop"}]}),
            ("openai", {"choices": [{"message": {"content": None}, "finish_reason": "stop"}]}),
            ("gemini", {"candidates": [{"content": {"parts": [{}]}, "finishReason": "STOP"}]}),
            ("gemini", {"candidates": [{"content": {"parts": {}}, "finishReason": "STOP"}]}),
            ("gemini", {"candidates": [{"content": {"parts": [
                {"text": "nonempty", "thought": "false"}]}, "finishReason": "STOP"}]}),
            ("responses", {"status": "completed", "output": [{"type": "message",
                           "content": [{"type": "bad_type", "text": "pass"}]}]}),
            ("responses", {"status": "completed", "output": []}),
            ("responses", {"status": "completed", "output": [],
                           "incomplete_details": {"reason": "max_output_tokens"}}),
            ("anthropic", {"content": [{"type": "bad_type", "text": "x"}], "stop_reason": "end_turn"}),
            ("anthropic", {"content": [{"type": "text"}], "stop_reason": "end_turn"}),
        ]:
            with self.subTest(route=route, reply=reply), self.assertRaises(RuntimeError):
                parse(route, reply)

    def test_refusals_and_truncation(self):
        from foresight_science.providers import finish_for_scoring
        for route, reply in [
            ("openai", {"choices": [{"message": {"refusal": "declined"}, "finish_reason": "stop"}]}),
            ("responses", {"status": "completed", "output": [{"type": "message",
                           "content": [{"type": "refusal", "refusal": "declined"}]}]}),
            ("anthropic", {"content": [], "stop_reason": "refusal"}),
            ("gemini", {"candidates": [{"finishReason": "SAFETY"}]}),
        ]:
            code, meta = parse(route, reply)
            self.assertFalse(code)
            result = score(dict(status="submission is empty", reward=0, cases={}),
                           1, finish=finish_for_scoring(meta))
            self.assertEqual(result["reason"], "refusal")
        code, meta = parse("gemini", {"candidates": [{"finishReason": "MAX_TOKENS"}]})
        self.assertFalse(code)
        self.assertEqual(finish_for_scoring(meta), "MAX_TOKENS")

    def test_provider_errors_do_not_score(self):
        for response in [{"error": {"message": "service unavailable"}},
                         {"choices": [{"message": {"content": ""}}]},
                         {"choices": [{"message": {"content": []}, "finish_reason": "length"}]}]:
            with self.assertRaises(RuntimeError):
                parse("openai", response)
