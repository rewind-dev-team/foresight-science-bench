"""Single-turn HTTP clients. Only the text of instruction.md leaves the host."""
import hashlib
from http.client import IncompleteRead
import json
import math
import os
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

ENDPOINTS = {
    "openai": ("OPENAI", "https://api.openai.com/v1"),
    "responses": ("OPENAI", "https://api.openai.com/v1"),
    "anthropic": ("ANTHROPIC", "https://api.anthropic.com/v1"),
    "gemini": ("GEMINI", "https://generativelanguage.googleapis.com/v1beta"),
}

RETRYABLE_HTTP_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})
MAX_RETRY_DELAY = 60.0


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request_parts(provider, model, text, tokens, effort=None, temperature=None):
    prefix, default = ENDPOINTS[provider]
    key = os.getenv(prefix + "_API_KEY")
    base = os.getenv(prefix + "_BASE_URL", default).rstrip("/")
    url = urlsplit(base)
    local = url.hostname in ("localhost", "127.0.0.1", "::1")
    if not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("Expected a base URL without credentials, query, or fragment")
    if url.scheme != "https" and not (local and url.scheme == "http"):
        raise ValueError("Use HTTPS or a loopback server")
    if not key and not local:
        raise ValueError(f"Set {prefix}_API_KEY")
    path, body = payload(provider, model, text, tokens, effort, temperature)
    headers = {"Content-Type": "application/json"}
    if provider == "anthropic":
        headers.update({"x-api-key": key or "", "anthropic-version": "2023-06-01"})
    elif provider == "gemini":
        headers["x-goog-api-key"] = key or ""
    elif key:
        headers["Authorization"] = "Bearer " + key
    return base + path, headers, body


def payload(provider, model, text, tokens, effort=None, temperature=None):
    if provider not in ENDPOINTS:
        raise ValueError("Unknown provider")
    if effort and provider not in ("openai", "responses"):
        raise ValueError("--effort is supported for openai and responses only")
    messages = [{"role": "user", "content": text}]
    if provider == "anthropic":
        path = "/messages"
        body = dict(model=model, messages=messages, max_tokens=tokens)
    elif provider == "gemini":
        path = f"/models/{quote(model, safe='')}:generateContent"
        body = {"contents": [{"role": "user", "parts": [{"text": text}]}],
                "generationConfig": {"maxOutputTokens": tokens}}
    else:
        if provider == "responses":
            path = "/responses"
            body = dict(model=model, input=messages, store=False, max_output_tokens=tokens)
            if effort:
                body["reasoning"] = {"effort": effort}
        else:
            path = "/chat/completions"
            body = dict(model=model, messages=messages, max_completion_tokens=tokens)
            if effort:
                body["reasoning_effort"] = effort
    if temperature is not None:
        settings = body["generationConfig"] if provider == "gemini" else body
        settings["temperature"] = temperature
    return path, body


def encode_body(body):
    return json.dumps(body, allow_nan=False).encode()


def request_digest(provider, model, body_sha256):
    """Bind the exact serialized body to its route and requested model."""
    identity = json.dumps([provider, model, body_sha256], separators=(",", ":"))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def check_provider_status(item):
    if not isinstance(item, dict):
        raise RuntimeError("Unexpected provider response")
    statuses = ("status", "finish_reason", "finishReason", "stop_reason", "reason")
    if (item.get("error") is not None or item.get("type") == "error"
            or any(isinstance(value, str) and value.strip().lower() in
                   {"error", "failed", "failure", "server_error", "internal_error"}
                   for value in map(item.get, statuses))):
        # Do not include response bodies or partial answers in the error log.
        raise RuntimeError("Provider returned an API error")


TERMINAL = {
    "openai": ("stop", "length", "content_filter"),
    "responses": ("completed", "max_output_tokens", "content_filter"),
    "anthropic": ("end_turn", "stop_sequence", "max_tokens", "refusal",
                  "model_context_window_exceeded"),
    "gemini": ("STOP", "MAX_TOKENS", "SAFETY", "RECITATION", "BLOCKLIST",
               "PROHIBITED_CONTENT", "SPII"),
}


def valid_model(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def valid_finish(provider, finish):
    return finish in TERMINAL.get(provider, ())


REFUSAL_FINISHES = {
    "openai": ("content_filter",),
    "responses": ("content_filter",),
    "anthropic": ("refusal",),
    "gemini": ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"),
}


def valid_refusal(provider, finish, refusal):
    if type(refusal) is not bool:
        return False
    if finish in REFUSAL_FINISHES[provider]:
        return refusal
    # These two formats can carry an explicit refusal in the message itself.
    return not refusal or provider in ("openai", "responses")


def check_response_blocks(blocks, *, incomplete=False):
    """Inspect structured output before extracting any code, including skipped items."""
    if not isinstance(blocks, list):
        raise RuntimeError("Unexpected provider response")
    for block in blocks:
        check_provider_status(block)
        if "status" in block:
            allowed = ("completed", "incomplete") if incomplete else ("completed",)
            _require_response(block["status"] in allowed)
        for field in ("content", "parts"):
            nested = block.get(field)
            if isinstance(nested, list):
                check_response_blocks(nested, incomplete=incomplete)
            elif isinstance(nested, dict):
                check_response_blocks([nested], incomplete=incomplete)


def _require_response(valid):
    if not valid:
        raise RuntimeError("Malformed or unsupported provider response")


def _single_choice(items):
    _require_response(isinstance(items, list) and len(items) == 1)
    check_response_blocks(items)
    return items[0]


def _text(block):
    _require_response(isinstance(block.get("text"), str))
    return block["text"]


def _responses_text(data):
    status = data.get("status")
    _require_response(status in ("completed", "incomplete"))
    output = data.get("output")
    check_response_blocks(output, incomplete=status == "incomplete")
    info = data.get("incomplete_details")
    finish = status
    if status == "incomplete":
        check_provider_status(info)
        finish = info.get("reason")
        _require_response(finish in ("max_output_tokens", "content_filter"))
    else:
        _require_response(info is None)
    parts = []
    refused = False
    messages = [item for item in output if item.get("type") == "message"]
    phased = any(item.get("phase") is not None for item in messages)
    if phased:
        # Never infer which of several answers was intended as the submission.
        phases = [m.get("phase") for m in messages]
        _require_response(phases == ["commentary"] * (len(phases) - 1) + ["final_answer"]
                          or (status == "incomplete" and set(phases) == {"commentary"}))
    else:
        _require_response(len(messages) <= 1)
    for item in output:
        if item.get("type") == "reasoning":
            continue
        _require_response(item.get("role", "assistant") == "assistant")
        _require_response(item.get("type") == "message" and
                          isinstance(item.get("content"), list))
        if item.get("phase") == "commentary":
            for part in item["content"]:
                _require_response(part.get("type") == "output_text")
                _text(part)
            continue
        for part in item["content"]:
            if part.get("type") == "refusal":
                _require_response(isinstance(part.get("refusal"), str) and part["refusal"].strip())
                refused = True
            else:
                _require_response(part.get("type") == "output_text")
                parts.append(_text(part))
    _require_response(parts or refused or status == "incomplete")
    return "".join(parts), finish, refused


def _gemini_text(data):
    choice = _single_choice(data.get("candidates"))
    finish = choice.get("finishReason")
    blocked = finish in REFUSAL_FINISHES["gemini"]
    allow_absent = blocked or finish == "MAX_TOKENS"
    content = choice.get("content", {} if allow_absent else None)
    _require_response(isinstance(content, dict) and content.get("role", "model") == "model")
    parts = content.get("parts", [] if allow_absent else None)
    _require_response(isinstance(parts, list))
    answer = []
    for part in parts:
        _require_response(type(part.get("thought", False)) is bool)
        text = _text(part)
        if not part.get("thought"):
            answer.append(text)
    _require_response(answer or allow_absent)
    return "".join(answer), finish, blocked


def finish_for_scoring(meta):
    """Keep the original finish value in the saved metadata."""
    if type(meta.get("refusal", False)) is not bool:
        raise ValueError("Invalid refusal flag")
    return "refusal" if meta.get("refusal") else meta.get("finish")


def parse(provider, data):
    check_provider_status(data)
    if provider != "responses" and "status" in data:
        _require_response(data["status"] == "completed")
    refused = False
    if provider == "openai":
        choice = _single_choice(data.get("choices"))
        message = choice.get("message")
        check_response_blocks([message])
        _require_response(message.get("role", "assistant") == "assistant")
        finish = choice.get("finish_reason")
        refusal = message.get("refusal")
        _require_response(refusal is None or isinstance(refusal, str))
        refused = bool(refusal and refusal.strip()) or finish == "content_filter"
        _require_response("content" in message or refused or finish == "length")
        _require_response(not message.get("tool_calls") and not message.get("function_call"))
        text = message.get("content")
        if text is None:
            _require_response(refused or finish == "length")
            text = ""
    elif provider == "responses":
        text, finish, refused = _responses_text(data)
        refused = refused or finish == "content_filter"
    elif provider == "anthropic":
        _require_response(data.get("role", "assistant") == "assistant")
        blocks = data.get("content")
        check_response_blocks(blocks)
        finish = data.get("stop_reason")
        refused = finish == "refusal"
        parts = []
        for block in blocks:
            if block.get("type") in ("thinking", "redacted_thinking"):
                continue
            _require_response(block.get("type") == "text")
            parts.append(_text(block))
        _require_response(parts or refused or finish in ("max_tokens", "model_context_window_exceeded"))
        text = "".join(parts)
    elif provider == "gemini":
        text, finish, refused = _gemini_text(data)
    else:
        raise ValueError("Unsupported provider")
    _require_response(isinstance(text, str))
    _require_response(valid_finish(provider, finish) and valid_refusal(provider, finish, refused))
    # Accept one optional Markdown fence around a complete program.
    code = re.fullmatch(r"\s*```(?:python|py)?[ \t]*\r?\n(?:(.*?)\r?\n)?```\s*", text, re.S | re.I)
    raw = data.get("usage") or data.get("usageMetadata")
    if provider == "gemini":
        raw = data.get("usageMetadata", raw)
    raw = raw if isinstance(raw, dict) else {}
    usage = {k: v for k, v in raw.items() if type(v) is int and v >= 0}
    if provider == "gemini":
        # Only an omitted thoughts count can default to zero. Retain a null
        # marker for an invalid count without recording the raw field.
        for key in ("candidatesTokenCount", "thoughtsTokenCount"):
            if key in raw and key not in usage:
                usage[key] = None
    return ((code[1] or "") if code else text).encode(), {
        "finish": finish, "refusal": refused, "returned_model": data.get("model") or data.get("modelVersion"),
        "usage": usage}


def output_count(provider, usage):
    """Use only reported output usage, including reported thinking once."""
    if not isinstance(usage, dict):
        return None
    if provider == "gemini":
        answer = usage.get("candidatesTokenCount")
        thinking = usage.get("thoughtsTokenCount", 0)
        if all(type(x) is int and x >= 0 for x in (answer, thinking)):
            return answer + thinking
        return None
    value = usage.get("completion_tokens" if provider == "openai" else "output_tokens")
    return value if type(value) is int and value >= 0 else None


def _retry_delay(attempt, base_backoff, exc=None):
    if isinstance(exc, HTTPError) and exc.headers is not None:
        try:
            retry_after = float(exc.headers.get("Retry-After", ""))
        except (TypeError, ValueError):
            pass
        else:
            if math.isfinite(retry_after) and retry_after >= 0:
                return min(MAX_RETRY_DELAY, retry_after)
    try:
        return min(MAX_RETRY_DELAY, math.ldexp(base_backoff, attempt))
    except OverflowError:
        return MAX_RETRY_DELAY


def validate_retry_options(retries, retry_backoff):
    if type(retries) is not int or retries < 0:
        raise ValueError("Expected a nonnegative integer for retries")
    if type(retry_backoff) in (int, float):
        try:
            delay = float(retry_backoff)
        except OverflowError:
            pass
        else:
            if math.isfinite(delay) and delay >= 0:
                return delay
    raise ValueError("Expected a nonnegative finite retry_backoff")


def generate(provider, model, prompt, tokens, effort, timeout, temperature=None,
             retries=0, retry_backoff=2.0):
    retry_backoff = validate_retry_options(retries, retry_backoff)
    url, headers, body = request_parts(provider, model, prompt, tokens, effort, temperature)
    encoded = encode_body(body)
    req = Request(url, encoded, headers)
    for attempt in range(retries + 1):
        try:
            with build_opener(NoRedirect()).open(req, timeout=timeout) as response:
                data = json.load(response)
            break
        except HTTPError as exc:
            exc.close()
            if exc.code not in RETRYABLE_HTTP_CODES or attempt == retries:
                raise RuntimeError(f"Model endpoint returned HTTP {exc.code}") from None
            time.sleep(_retry_delay(attempt, retry_backoff, exc))
        except (URLError, TimeoutError, OSError, IncompleteRead):
            if attempt == retries:
                raise RuntimeError("Model endpoint connection failed") from None
            time.sleep(_retry_delay(attempt, retry_backoff))
        except (ValueError, KeyError, TypeError, IndexError):
            raise RuntimeError("Unexpected model response format") from None
    try:
        code, meta = parse(provider, data)
        _require_response(valid_model(meta["returned_model"]))
        meta["request_body_sha256"] = hashlib.sha256(encoded).hexdigest()
        meta["request_sha256"] = request_digest(provider, model, meta["request_body_sha256"])
        return code, meta
    except (ValueError, KeyError, TypeError, IndexError):
        raise RuntimeError("Unexpected model response format") from None
