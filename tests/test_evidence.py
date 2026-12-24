import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from foresight_science.cli import parser, generation_options
from foresight_science.dataset import REFS, sha
from foresight_science.evaluator import check_concurrency, check_session_concurrency, run, save, save_bytes
from foresight_science.metrics import score
from foresight_science.providers import ENDPOINTS, encode_body, generate, payload, request_digest, request_parts
from tools.check_runs import check, same_json


class EvidenceTests(unittest.TestCase):
    def test_interrupted_answer_is_never_regenerated(self):
        for target in ("pending.json", "solve.py", "submission.json"):
            with (self.subTest(target=target), TemporaryDirectory() as tmp,
                  patch("foresight_science.evaluator.archive"),
                  patch("foresight_science.evaluator.image_id", return_value="image"),
                  patch("foresight_science.evaluator.read_file", return_value=b"prompt"),
                  patch("foresight_science.evaluator.grade") as grade, patch("sys.stderr")):
                folder = Path(tmp) / "run"
                task = folder / "fs-09"
                def options(*flags):
                    args = parser().parse_args(["evaluate", "--out", str(folder), *flags])
                    generation_options(args)
                    return args

                def interrupt(path, data):
                    if path.name == target:
                        raise OSError("interrupted write")
                    save_bytes(path, data)

                args = options("--model", "mock", "--task", "fs-09")
                body = payload("openai", "mock", "prompt", args.max_tokens)[1]
                digest = sha(encode_body(body))
                code = "print('α')\r\n".encode()
                answer = code, dict(returned_model="stable", finish="stop", refusal=False,
                    usage={"completion_tokens": 10}, request_body_sha256=digest,
                    request_sha256=request_digest("openai", "mock", digest))
                with (patch("foresight_science.evaluator.generate", return_value=answer) as send,
                      patch("foresight_science.evaluator.save_bytes", side_effect=interrupt)):
                    with self.assertRaisesRegex(RuntimeError, "Incomplete run"):
                        run(args)
                    send.assert_called_once()
                grade.assert_not_called()
                pending = task / "pending.json"
                self.assertTrue(pending.is_file())
                with patch("foresight_science.evaluator.generate") as resend:
                    if target == "pending.json":
                        with self.assertRaisesRegex(ValueError, "answer unknown"):
                            run(options("--resume"))
                        self.assertEqual(pending.read_bytes(), b"")
                    else:
                        if target == "submission.json":
                            (task / "solve.py").write_bytes(b"changed")
                            with self.assertRaisesRegex(ValueError, "differs from pending"):
                                run(options("--resume"))
                            self.assertEqual((task / "solve.py").read_bytes(), b"changed")
                            (task / "solve.py").write_bytes(code)
                        grade.return_value = dict(task="fs-09", details={}, outcome="program_error",
                                                  q=0., eap=0.)
                        self.assertTrue(run(options("--resume"))["complete"])
                        self.assertEqual(grade.call_args.args[2], code)
                        self.assertEqual((task / "solve.py").read_bytes(), code)
                        self.assertFalse(pending.exists())
                    resend.assert_not_called()

    def test_orphaned_submission_blocks_all_requests(self):
        for name in ("solve.py", "submission.json", "score.json", "details.json"):
            with (self.subTest(name=name), TemporaryDirectory() as tmp,
                  patch("foresight_science.evaluator.archive"),
                  patch("foresight_science.evaluator.image_id", return_value="image"),
                  patch("foresight_science.evaluator.read_file", return_value=b"prompt"),
                  patch("foresight_science.evaluator.generate", side_effect=RuntimeError("503")) as send,
                  patch("sys.stderr")):
                folder = Path(tmp) / "run"
                args = parser().parse_args(["evaluate", "--out", str(folder), "--task", "fs-09",
                                            "--model", "mock"])
                generation_options(args)
                with self.assertRaises(RuntimeError):
                    run(args)
                orphan = folder / "fs-09" / name
                orphan.write_bytes(b"original")
                args.resume = True
                with self.assertRaisesRegex(ValueError, "Incomplete submission"):
                    run(args)
                self.assertEqual(orphan.read_bytes(), b"original")
                send.assert_called_once()

    def test_resume_requires_existing_run(self):
        with TemporaryDirectory() as tmp:
            for tail in ([], ["--out", str(Path(tmp) / "missing")]):
                args = parser().parse_args(["evaluate", "--resume", *tail])
                with self.assertRaisesRegex(ValueError, "--resume requires --out"):
                    generation_options(args)

    def test_atomic_save_failure(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.json"
            save_bytes(path, b"original")
            with patch("foresight_science.evaluator.os.replace", side_effect=OSError("failed")):
                with self.assertRaises(OSError):
                    save_bytes(path, b"replacement")
            self.assertEqual(path.read_bytes(), b"original")
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_resume_verified_checkpoints(self):
        def read_file(bundle, name):
            return b'{"shapes":{"x":[1]}}' if name.endswith("spec.json") else name.encode()

        def grade(bundle, task, code, image, finish=None):
            ref = REFS[task]
            details = dict(status="submission is empty", task_id=task, reward=0, cases={},
                           cases_required=["A", "B"], timeout_sec=25*ref, t_ref_s=ref)
            return dict(task=task, image=image, code_sha256=sha(code), t_ref_s=ref, limit_s=25*ref,
                        **score(details, ref, task=task, finish=finish, source_bytes=len(code)), details=details)

        for count in (2, 50):
            ids = sorted(REFS)[:count]
            last_prompt = f"{ids[-1]}/instruction.md"
            returned = "mock-version"
            fail = True

            def generate(provider, model, prompt, tokens, effort, timeout, temperature=None, **kwargs):
                if fail and prompt == last_prompt:
                    raise RuntimeError("Model endpoint returned HTTP 503")
                body_hash = sha(encode_body(payload(provider, model, prompt, tokens, effort, temperature)[1]))
                return b"", dict(returned_model=returned, finish="max_output_tokens", refusal=False,
                                 usage={"output_tokens": 12}, request_body_sha256=body_hash,
                                 request_sha256=request_digest(provider, model, body_hash))

            with (self.subTest(count=count), TemporaryDirectory() as tmp,
                  patch("foresight_science.evaluator.task_ids", side_effect=lambda task=None: [task] if task else ids),
                  patch("foresight_science.evaluator.archive"),
                  patch("foresight_science.evaluator.read_file", side_effect=read_file),
                  patch("foresight_science.evaluator.image_id", return_value="image"),
                  patch("foresight_science.evaluator.generate", side_effect=generate) as send,
                  patch("foresight_science.evaluator.grade", side_effect=grade) as grading,
                  patch("tools.check_runs.read_file", side_effect=read_file), patch("sys.stderr")):
                folder = Path(tmp) / "run"

                def options(*flags):
                    args = parser().parse_args(["evaluate", "--out", str(folder), *flags])
                    generation_options(args)
                    return args

                args = options("--model", "alias", "--provider", "responses", "--effort", "high",
                               "--temperature", "0.5", "--max-tokens", "256", "--request-timeout", "20",
                               "--retries", "0", "--retry-backoff", "1.5")
                with self.assertRaisesRegex(RuntimeError, "Incomplete run"):
                    run(args)
                self.assertEqual(send.call_count, count)
                self.assertEqual(grading.call_count, count - 1)
                config = json.loads((folder / "run.json").read_bytes())
                previous_errors = (folder / "errors.jsonl").read_bytes()
                self.assertFalse(json.loads((folder / "summary.json").read_bytes())["complete"])
                self.assertTrue((folder / "errors.jsonl").is_file())
                send.reset_mock()
                grading.reset_mock()
                inherited = options("--resume")
                for key in ("model", "provider", "effort", "temperature", "max_tokens", "workers",
                            "request_timeout", "retries", "retry_backoff"):
                    self.assertEqual(getattr(inherited, key), getattr(args, key))
                if count == 2:
                    for flags in (("--model", "wrong"), ("--temperature", "0"), ("--provider", "openai"),
                                  ("--effort", "low"), ("--max-tokens", "512"), ("--task", ids[0])):
                        with self.assertRaises(ValueError):
                            run(options("--resume", *flags))
                    settings = Path(tmp) / "settings.toml"
                    settings.write_text('model="wrong"\nworkers=2\nretries=1\nretry_backoff=0', encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "model"):
                        run(options("--resume", "--config", str(settings)))
                    override = options("--resume", "--config", str(settings), "--model", "alias", "--retries", "2")
                    self.assertEqual((override.model, override.workers, override.retries, override.retry_backoff),
                                     ("alias", 2, 2, 0.0))
                    first = folder / ids[0]
                    for filename, data in (("solve.py", b"tampered"), ("submission.json", b"{}"),
                                           ("score.json", b"{}"), ("details.json", b"{}")):
                        path = first / filename
                        original = path.read_bytes()
                        path.write_bytes(data)
                        with self.assertRaisesRegex(ValueError, "Invalid checkpoint"):
                            run(options("--resume"))
                        self.assertEqual(path.read_bytes(), data)
                        path.write_bytes(original)
                    meta_path = first / "submission.json"
                    meta = json.loads(meta_path.read_bytes())
                    for change in (dict(prompt_sha256="wrong"), dict(request_body_sha256="wrong"),
                                   dict(request_sha256="wrong"), dict(finish="unknown"),
                                   dict(refusal="false"), dict(returned_model=" "),
                                   dict(finished_utc="2999-01-01T00:00:00Z")):
                        save(meta_path, dict(meta, **change))
                        with self.assertRaisesRegex(ValueError, "Invalid checkpoint"):
                            run(options("--resume"))
                    save(meta_path, meta)
                    send.assert_not_called()
                    grading.assert_not_called()
                    # A response from a different model invalidates the entire resumed run.
                    fail, returned = False, "other-version"
                    with self.assertRaisesRegex(RuntimeError, "varying returned model"):
                        run(options("--resume"))
                    grading.assert_not_called()
                    send.reset_mock()
                    # A third missing task must not trigger a request if two
                    # stored model IDs are already incompatible.
                    config_path = folder / "run.json"
                    mixed = json.loads(config_path.read_bytes())
                    save(config_path, dict(mixed, tasks=ids + ["fs-03"]))
                    before = (folder / "errors.jsonl").read_bytes()
                    with self.assertRaisesRegex(ValueError, "varying returned model"):
                        run(options("--resume"))
                    self.assertEqual((folder / "errors.jsonl").read_bytes(), before)
                    send.assert_not_called()
                    save(config_path, mixed)
                    # Restore the incomplete checkpoint layout for the successful attempt.
                    for name in ("solve.py", "submission.json"):
                        (folder / ids[-1] / name).unlink()
                    returned = "mock-version"
                    send.reset_mock()
                fail = False
                report = run(options("--resume", "--workers", "2", "--retries", "1", "--request-timeout", "30"))
                self.assertTrue(report["complete"])
                self.assertEqual(report["scored"], count)
                self.assertFalse((folder / "errors.jsonl").exists())
                send.assert_called_once()
                self.assertEqual(send.call_args.args[2], last_prompt)
                self.assertEqual(send.call_args.kwargs["retries"], 1)
                self.assertEqual(send.call_args.kwargs["retry_backoff"], 1.5)
                grading.assert_called_once()
                self.assertEqual(grading.call_args.args[1], ids[-1])
                resumed = json.loads((folder / "run.json").read_bytes())
                sessions = resumed["request_sessions"]
                self.assertEqual((folder / "errors.before-session-1.jsonl").read_bytes(), previous_errors)
                self.assertEqual((sessions[0]["request_timeout"], sessions[0]["retries"]), (20, 0))
                self.assertEqual((sessions[-1]["request_timeout"], sessions[-1]["retries"]), (30, 1))
                for task in ids:
                    meta = json.loads((folder / task / "submission.json").read_bytes())
                    self.assertEqual(meta["request_session"], len(sessions)-1 if task == ids[-1] else 0)
                self.assertEqual(resumed["started_utc"], config["started_utc"])
                self.assertEqual((resumed["workers"], resumed["retries"], resumed["request_timeout"]), (2, 1, 30))
                if count == 50:
                    self.assertEqual(check([folder], None)["runs"][0]["metrics"]["tasks"], 50)
                    bad = [dict(sessions[0], retry_backoff=-1), *sessions[1:]]
                    save(folder / "run.json", dict(resumed, request_sessions=bad))
                    with self.assertRaisesRegex(ValueError, "retry_backoff"):
                        check([folder], None)
                    with self.assertRaisesRegex(ValueError, "retry_backoff"):
                        run(options("--resume"))
                    send.assert_called_once()
                else:
                    # An interruption between details and score saves only needs grading.
                    (folder / ids[0] / "score.json").unlink()
                    (folder / "summary.json").unlink()
                    send.reset_mock()
                    grading.reset_mock()
                    self.assertTrue(run(options("--resume"))["complete"])
                    send.assert_not_called()
                    grading.assert_called_once()
                    self.assertEqual(grading.call_args.args[1], ids[0])

    def test_blind_generation_request(self):
        prompt = "Solve the supplied task."
        messages = [{"role": "user", "content": prompt}]
        bodies = {
            "openai": dict(model="mock", messages=messages, max_completion_tokens=256),
            "responses": dict(model="mock", input=messages, store=False, max_output_tokens=256),
            "anthropic": dict(model="mock", messages=messages, max_tokens=256),
            "gemini": dict(contents=[{"role": "user", "parts": [{"text": prompt}]}],
                           generationConfig={"maxOutputTokens": 256}),
        }
        self.assertEqual(set(bodies), set(ENDPOINTS))
        for provider, body in bodies.items():
            prefix = ENDPOINTS[provider][0]
            with (self.subTest(provider=provider), TemporaryDirectory() as tmp,
                  patch.dict(os.environ, {prefix + "_API_KEY": "dummy"}, clear=True),
                  patch("foresight_science.evaluator.archive", return_value="bundle") as archive,
                  patch("foresight_science.evaluator.read_file", return_value=prompt.encode()) as read,
                  patch("foresight_science.evaluator.image_id", return_value="image"),
                  patch("foresight_science.evaluator.grade") as grade,
                  patch("foresight_science.providers.build_opener") as opener,
                  patch("sys.stderr")):
                args = parser().parse_args(["evaluate", "--provider", provider, "--model", "mock",
                                            "--max-tokens", "256", "--task", "fs-01",
                                            "--out", str(Path(tmp) / "run")])
                generation_options(args)
                # Stop at the HTTP boundary and inspect the actual serialized request.
                send = opener.return_value.open
                send.side_effect = RuntimeError("offline capture")
                with self.assertRaisesRegex(RuntimeError, "Incomplete run"):
                    run(args)
                archive.assert_called_once_with(args.data)
                read.assert_called_once_with("bundle", "fs-01/instruction.md")
                send.assert_called_once()
                self.assertEqual(json.loads(send.call_args.args[0].data), body)
                grade.assert_not_called()

    def test_concurrency_boundaries(self):
        cfg = dict(workers=2, request_sessions=[dict(workers=1), dict(workers=2)])
        check_session_concurrency(cfg, {1: [(1, 4), (2, 3)]})
        with self.assertRaisesRegex(ValueError, "exceed workers"):
            check_session_concurrency(cfg, {0: [(1, 4), (2, 3)]})
        check_concurrency([(2, 4), (1, 2), (3, 3)], 1)
        check_concurrency([(1, 4), (1, 2), (2, 3)], 2)
        with self.assertRaisesRegex(ValueError, "exceed workers"):
            check_concurrency([(1, 4), (2, 4), (3, 4)], 2)

    def test_score_types(self):
        self.assertTrue(same_json({"q": 0.0, "n": [1]}, {"n": [1], "q": 0.0}))
        for wrong in (True, 1.0, "1", None):
            self.assertFalse(same_json([{"passed": 1}], [{"passed": wrong}]))

    def test_large_program_is_one_failure(self):
        from foresight_science.grader import grade
        from foresight_science.metrics import score
        from foresight_science.verifier import MAX_SOURCE_BYTES
        code = b"x" * (MAX_SOURCE_BYTES + 1)
        with patch("foresight_science.grader.docker") as docker:
            row = grade(None, "fs-01", code, "image")
            docker.assert_not_called()
        self.assertEqual((row["outcome"], row["reason"], row["q"], row["eap"]),
                         ("generation_failure", "source_limit_exceeded", 0., 0.))
        with self.assertRaises(RuntimeError):
            score(row["details"], REFS["fs-01"], task="fs-01", source_bytes=len(code)-1)

    def test_size_limit_and_missing_usage_preserve_accuracy(self):
        from foresight_science.verifier import MAX_SOURCE_BYTES
        from contextlib import redirect_stderr
        from io import StringIO
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "run"
            args = parser().parse_args(["evaluate", "--model", "mock", "--out", str(folder)])
            generation_options(args)
            messages = [(b"x" * (MAX_SOURCE_BYTES + 1),
                         dict(returned_model="mock", finish="stop", usage=usage))
                        for usage in ({}, {"completion_tokens": 12})]
            log = StringIO()
            with (patch("foresight_science.evaluator.task_ids", return_value=["fs-01", "fs-02"]),
                  patch("foresight_science.evaluator.archive"),
                  patch("foresight_science.evaluator.read_file", return_value=b"task"),
                  patch("foresight_science.evaluator.generate", side_effect=messages),
                  patch("foresight_science.evaluator.image_id", return_value="image"),
                  patch("foresight_science.grader.docker") as docker, redirect_stderr(log)):
                report = run(args)
                docker.assert_not_called()
            self.assertTrue(report["complete"])
            metrics = report["metrics"]
            self.assertEqual(metrics["generation_failure_reasons"], {"source_limit_exceeded": 2})
            self.assertEqual((metrics["tasks"], metrics["token_usage_tasks"]), (2, 1))
            self.assertNotIn("output_tokens", metrics)
            self.assertIn("1/2", log.getvalue())

    def test_temperature_policy(self):
        for provider, (prefix, _) in ENDPOINTS.items():
            with patch.dict(os.environ, {prefix + "_API_KEY": "dummy"}, clear=True):
                for temp in (0.0, None):
                    _, _, body = request_parts(provider, "model", "abc", 123, temperature=temp)
                    config = body.get("generationConfig", body)
                    self.assertEqual("temperature" in config, temp is not None)
                    self.assertEqual(config.get("temperature"), temp)
                    self.assertNotIn("dummy", encode_body(body).decode())
        for invalid in ("nan", "inf", "-1"):
            args = parser().parse_args(["evaluate", "--model", "test", "--temperature", invalid])
            with self.assertRaises(ValueError):
                generation_options(args)

    def test_model_identity_binds_gemini_request(self):
        reply = {"modelVersion": "mock-v1", "candidates": [
                {"content": {"parts": [{"text": "pass"}]}, "finishReason": "STOP"}]}
        with (patch.dict(os.environ, {"GEMINI_API_KEY": "dummy"}, clear=True),
              patch("foresight_science.providers.build_opener") as opener):
            opener.return_value.open.return_value.__enter__.return_value.read.return_value = json.dumps(reply)
            def submit(model, prompt="sample"):
                return generate("gemini", model, prompt, 128, None, 5)[1]

            first, other = submit("model-a"), submit("model-b")
            self.assertEqual(first["request_body_sha256"], other["request_body_sha256"])
            self.assertNotEqual(first["request_sha256"], other["request_sha256"])
            self.assertNotEqual(first["request_sha256"], submit("model-a", "changed")["request_sha256"])
            os.environ["GEMINI_API_KEY"] = "rotated"
            self.assertEqual(first["request_sha256"], submit("model-a")["request_sha256"])
            self.assertNotEqual(first["request_sha256"],
                                request_digest("responses", "model-a", first["request_body_sha256"]))

    def test_service_error_invalidates_run_before_grading(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "result"
            args = parser().parse_args(["evaluate", "--model", "test", "--task", "fs-01",
                                        "--out", str(folder)])
            generation_options(args)
            reply = {"choices": [{"message": {"content": "partial"}, "finish_reason": "error",
                                  "error": {"message": "internal server error"}}]}
            with (patch.dict(os.environ, {"OPENAI_API_KEY": "dummy"}, clear=True),
                  patch("foresight_science.evaluator.archive"),
                  patch("foresight_science.evaluator.image_id", return_value="image"),
                  patch("foresight_science.evaluator.read_file", return_value=b"sample"),
                  patch("foresight_science.providers.build_opener") as opener,
                  patch("foresight_science.evaluator.grade") as grade):
                opener.return_value.open.return_value.__enter__.return_value.read.return_value = json.dumps(reply)
                with self.assertRaisesRegex(RuntimeError, "Incomplete run"):
                    run(args)
                grade.assert_not_called()
            summary = json.loads((folder / "summary.json").read_bytes())
            self.assertFalse(summary["complete"])
            self.assertEqual(summary["scored"], 0)
            self.assertNotIn("metrics", summary)
            self.assertFalse((folder / "fs-01/solve.py").exists())
            error = json.loads((folder / "errors.jsonl").read_bytes())
            self.assertEqual(error["stage"], "generation")
            self.assertEqual(error["reason"], "Provider returned an API error")

    def test_model_switch_prevents_grading_and_aggregation(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "mixed"
            args = parser().parse_args(["evaluate", "--model", "alias", "--out", str(folder)])
            generation_options(args)
            with (patch("foresight_science.evaluator.task_ids", return_value=["fs-01", "fs-02"]),
                  patch("foresight_science.evaluator.archive"),
                  patch("foresight_science.evaluator.image_id", return_value="image"),
                  patch("foresight_science.evaluator.read_file", return_value=b"example"),
                  patch("foresight_science.evaluator.generate", side_effect=[
                      (b"pass", {"returned_model": "one"}), (b"pass", {"returned_model": "two"})]),
                  patch("foresight_science.evaluator.grade") as grade,
                  patch("sys.stderr")):
                with self.assertRaisesRegex(RuntimeError, "varying returned model"):
                    run(args)
                grade.assert_not_called()
            report = json.loads((folder / "summary.json").read_bytes())
            self.assertIs(report["complete"], False)
            self.assertNotIn("metrics", report)

    def test_new_run_and_corruption(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "test"
            args = parser().parse_args(["evaluate", "--model", "test", "--temperature", "0",
                                        "--out", str(folder)])
            generation_options(args)
            reply = {"choices": [{"message": {"content": ""}, "finish_reason": "length"}],
                     "model": "mock-version", "usage": {"completion_tokens": 123}}
            def grade(bundle, task, code, image, finish=None):
                ref = REFS[task]
                return dict(task=task, image=image, code_sha256=sha(code), t_ref_s=ref, limit_s=25*ref,
                            outcome="generation_failure", reason="output_budget_exhausted",
                            q=0.0, eap=0.0, wall_s=[],
                            details=dict(status="submission is empty", task_id=task, reward=0, cases={},
                                         cases_required=["A", "B"],
                                         timeout_sec=25*ref, t_ref_s=ref))

            with (patch.dict(os.environ, {"OPENAI_API_KEY": "dummy"}, clear=True),
                  patch("foresight_science.evaluator.archive"),
                  patch("foresight_science.evaluator.image_id", return_value="image"),
                  patch("foresight_science.evaluator.read_file", return_value=b"sample"),
                  patch("foresight_science.providers.build_opener") as opener,
                  patch("foresight_science.evaluator.grade", side_effect=grade),
                  patch("tools.check_runs.read_file", side_effect=lambda _, name:
                        b'{"shapes":{"x":[1]}}' if name.endswith("spec.json") else b"sample"),
                  patch("sys.stderr")):
                opener.return_value.open.return_value.__enter__.return_value.read.return_value = json.dumps(reply)
                run(args)
                self.assertEqual(check([folder], None)["runs"][0]["metrics"]["tasks"], 50)
                path = folder / "summary.json"
                original = json.loads(path.read_bytes())
                config_path = folder / "run.json"
                config = json.loads(config_path.read_bytes())
                for key in ("workers", "request_timeout"):
                    for invalid in (0, -1, True, 1.5, "1", None):
                        save(config_path, dict(config, **{key: invalid}))
                        with self.assertRaisesRegex(ValueError, key):
                            check([folder], None)
                for invalid in (-1, True, 1.5, "1", None):
                    save(config_path, dict(config, retries=invalid))
                    with self.assertRaisesRegex(ValueError, "retries"):
                        check([folder], None)
                for invalid in (-10, True, "2", None):
                    save(config_path, dict(config, retry_backoff=invalid))
                    with self.assertRaisesRegex(ValueError, "retry_backoff"):
                        check([folder], None)
                save(config_path, dict(config, workers=1))
                records = {}
                for task in sorted(REFS)[:2]:
                    request_path = folder / task / "submission.json"
                    records[request_path] = json.loads(request_path.read_bytes())
                    save(request_path, dict(records[request_path], started_utc=config["started_utc"],
                                            finished_utc=original["finished_utc"]))
                with self.assertRaisesRegex(ValueError, "exceed workers"):
                    check([folder], None)
                for request_path, request in records.items():
                    save(request_path, request)
                save(config_path, config)
                score_path = folder / sorted(REFS)[0] / "score.json"
                saved_score = json.loads(score_path.read_bytes())
                save(score_path, dict(saved_score, q=False))
                with self.assertRaisesRegex(ValueError, "score mismatch"):
                    check([folder], None)
                save(score_path, saved_score)
                for mutation in ({"complete": "false"}, {"complete": 1},
                                 {"metrics": dict(original["metrics"], passed=False)},
                                 {"rows": [dict(original["rows"][0], q=False), *original["rows"][1:]]},
                                 {"over_budget_tasks": ["fs-01"]}):
                    save(path, dict(original, **mutation))
                    with self.assertRaises(ValueError):
                        check([folder], None)
                save(path, original)
                detail_path = folder / sorted(REFS)[0] / "details.json"
                detail = json.loads(detail_path.read_bytes())
                for mutation, message in [({"task_id": "fs-02"}, "task ID mismatch"),
                                          ({"suite_wall_s": 100}, "empty submission verdict"),
                                          ({"cases_required": []}, "required studies"),
                                          ({"reward": 1}, "empty submission verdict")]:
                    save(detail_path, dict(detail, **mutation))
                    with self.assertRaisesRegex(ValueError, message):
                        check([folder], None)
                save(detail_path, detail)
                meta = folder / sorted(REFS)[0] / "submission.json"
                record = json.loads(meta.read_bytes())
                for mutation, reason in [
                    ({"request_session": True}, "session index"),
                    ({"request_session": 2}, "session index"),
                    ({"returned_model": "   "}, "model ID"),
                    ({"returned_model": 123}, "model ID"),
                    ({"started_utc": "2000-01-01T00:00:00Z"}, "request times"),
                    ({"finished_utc": "2999-01-01T00:00:00Z"}, "request times"),
                    ({"started_utc": "2020-01-01T00:00:00"}, "UTC"),
                    ({"finish": "in_progress"}, "finish metadata"),
                    ({"finish": "content_filter", "refusal": False}, "refusal metadata"),
                    ({"refusal": "false"}, "refusal metadata"),
                ]:
                    save(meta, dict(record, **mutation))
                    with self.assertRaisesRegex(ValueError, reason):
                        check([folder], None)
                save(meta, record)
                request = opener.return_value.open.call_args.args[0]
                self.assertEqual(record["request_body_sha256"], sha(request.data))
                save(meta, dict(record, request_body_sha256="bad"))
                with self.assertRaisesRegex(ValueError, "request drift"):
                    check([folder], None)
                for digest in ("bad", None):
                    changed = dict(record, request_sha256=digest)
                    if digest is None:
                        changed.pop("request_sha256")
                    save(meta, changed)
                    with self.assertRaisesRegex(ValueError, "request identity mismatch"):
                        check([folder], None)
                save(meta, record)
                second = Path(tmp) / "other"
                second.mkdir()
                cfg = json.loads((folder / "run.json").read_bytes())
                for change in (dict(max_output_tokens=5), dict(temperature=None)):
                    save(second / "run.json", dict(cfg, model="other", **change))
                    with self.assertRaisesRegex(ValueError, "policy differs"):
                        check([folder, second], None)
