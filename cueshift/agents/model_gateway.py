"""One vision turn in, one positional robot action out. No SDK or simulator import."""

import base64
import json
import math
import os
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from http.client import HTTPException

# A custom API root never inherits a vendor credential.
_DEFAULTS = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "anthropic": ("https://api.anthropic.com/v1", "ANTHROPIC_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta", "GEMINI_API_KEY"),
}
PROVIDERS = ("codex-cli", *_DEFAULTS)
_INSTRUCTION = (
    'Return one JSON object with exactly {"name":string, "args":array of numbers '
    'or strings, "evidence":string}. No markdown or extra text.\n'
)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        # Never forward a camera frame or credentials, including on HTTP 307/308.
        return None


def _endpoint(provider, model, root):
    parsed = urllib.parse.urlsplit(root)
    local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if (
        not parsed.hostname
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
        or "\\" in root
        or any(c.isspace() for c in root)
        or not (parsed.scheme == "https" or (parsed.scheme == "http" and local))
    ):
        raise ValueError(
            "Use an HTTPS or loopback HTTP API root without credentials or query"
        )
    base = root.rstrip("/")
    if provider == "gemini":
        name = model.removeprefix("models/")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError("Expected a Gemini model ID")
        return f"{base}/models/{name}:generateContent"
    return base + ("/messages" if provider == "anthropic" else "/chat/completions")


def _payload(provider, model, prompt, png):
    image = base64.b64encode(png).decode("ascii")
    text = _INSTRUCTION + prompt
    if provider == "gemini":
        parts = [
            {"text": text},
            {"inlineData": {"mimeType": "image/png", "data": image}},
        ]
        return {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
    content = [{"type": "text", "text": text}]
    data = {"model": model, "messages": [{"role": "user", "content": content}]}
    if provider == "anthropic":
        data["max_tokens"] = 2048
        source = {"type": "base64", "media_type": "image/png", "data": image}
        content.append({"type": "image", "source": source})
    else:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + image},
            }
        )
    return data


def _post(provider, url, key_name, payload, timeout):
    key = os.getenv(key_name)
    if not key and key_name != "ROBOT_API_KEY":
        raise RuntimeError(f"Set {key_name} to call {provider}")
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"))
    req.add_header("Content-Type", "application/json")
    if provider == "anthropic":
        req.add_header("anthropic-version", "2023-06-01")
    if key:
        if provider in ("openai", "deepseek"):
            req.add_unredirected_header("Authorization", "Bearer " + key)
        else:
            header = "x-api-key" if provider == "anthropic" else "x-goog-api-key"
            req.add_unredirected_header(header, key)
    try:
        with urllib.request.build_opener(_NoRedirect()).open(
            req, timeout=timeout
        ) as res:
            return json.load(res)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise RuntimeError(f"{provider} HTTP {exc.code}") from None
    except (OSError, HTTPException, ValueError):
        # Raw errors and provider bodies can contain headers, prompts or images.
        raise RuntimeError(f"{provider} connection or response error") from None


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def _parse(provider, reply):
    """Keep only the action, returned model ID and numeric token counts."""
    try:
        usage = reply.get("usage") or {}
        actual = reply.get("model")
        if provider == "gemini":
            actual = reply.get("modelVersion")
            usage = reply.get("usageMetadata") or {}
            inputs, outputs = (
                usage.get("promptTokenCount"),
                usage.get("candidatesTokenCount"),
            )
            (candidate,) = reply["candidates"]
            parts = candidate["content"]["parts"]
            if any("functionCall" in part for part in parts):
                raise ValueError
            (text,) = [p["text"] for p in parts if not p.get("thought")]
        elif provider == "anthropic":
            inputs, outputs = usage.get("input_tokens"), usage.get("output_tokens")
            blocks = reply["content"]
            if any(
                p["type"] not in ("text", "thinking", "redacted_thinking")
                for p in blocks
            ):
                raise ValueError
            (text,) = [p["text"] for p in blocks if p["type"] == "text"]
        else:
            inputs, outputs = usage.get("prompt_tokens"), usage.get("completion_tokens")
            (choice,) = reply["choices"]
            msg = choice["message"]
            if msg.get("tool_calls") or msg.get("function_call") or msg.get("refusal"):
                raise ValueError
            text = msg["content"]
        if actual is not None and not isinstance(actual, str):
            raise ValueError
        action = json.loads(text, object_pairs_hook=_unique)
        return action, actual, {"input_tokens": inputs, "output_tokens": outputs}
    except (AttributeError, KeyError, TypeError, ValueError):
        raise RuntimeError(f"{provider} did not return one JSON action") from None


def _validate(action, allowed):
    def valid_arg(arg):
        return type(arg) in (int, str) or (type(arg) is float and math.isfinite(arg))

    if not (
        isinstance(action, dict)
        and set(action) == {"name", "args", "evidence"}
        and isinstance(action["name"], str)
        and action["name"].strip()
        and (allowed is None or action["name"] in allowed)
        and isinstance(action["args"], list)
        and (action["name"] != "finish" or not action["args"])
        and all(valid_arg(arg) for arg in action["args"])
        and isinstance(action["evidence"], str)
    ):
        raise RuntimeError("Invalid robot action or disallowed action name")


class _Predictor:
    def __init__(self, provider, model, base_url, timeout, allowed_actions):
        self.provider = provider
        self.actual = None
        self.allowed = None if allowed_actions is None else frozenset(allowed_actions)
        if provider == "codex-cli":
            if base_url is not None:
                raise ValueError("codex-cli uses its own transport")
            from importlib import import_module

            cv = import_module("cueshift.agents.codex_vision")

            if model is not None and model != cv.MODEL:
                raise ValueError("Set CUESHIFT_CODEX_MODEL before starting the runner")
            self.infer = cv.infer
            model = cv.MODEL
        elif provider in _DEFAULTS:
            if not isinstance(model, str) or not model.strip():
                raise ValueError("Specify a vision-capable model ID")
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("Use a positive HTTP timeout")
            root, key = _DEFAULTS[provider]
            self.key_name = key if base_url is None else "ROBOT_API_KEY"
            self.url = _endpoint(
                provider, model, root if base_url is None else base_url
            )
            self.timeout = timeout
        else:
            raise ValueError(f"Expected one of {PROVIDERS}")
        self.model = self.requested = model

    def __call__(self, prompt, png):
        self.actual = None
        if self.provider == "codex-cli":
            try:
                action, usage = self.infer(prompt, png)
            except (OSError, subprocess.SubprocessError, RuntimeError, ValueError):
                raise RuntimeError("codex-cli inference failed") from None
        else:
            payload = _payload(self.provider, self.model, prompt, png)
            reply = _post(self.provider, self.url, self.key_name, payload, self.timeout)
            action, self.actual, usage = _parse(self.provider, reply)
        _validate(action, self.allowed)
        meta = {
            "provider": self.provider,
            "requested_model": self.model,
            "actual_model": self.actual,
        }
        for field in ("input_tokens", "output_tokens"):
            value = (usage or {}).get(field)
            if type(value) is int and value >= 0:
                meta[field] = value
        return action, meta


def make_predictor(
    provider, model=None, *, base_url=None, timeout=90, allowed_actions=None
):
    """Build a callable (prompt, png) -> (action, metadata).

    HTTP roots include any version path. Custom roots use only ROBOT_API_KEY
    (optional). Codex CLI keeps its existing isolated process and timeout.
    """
    return _Predictor(provider, model, base_url, timeout, allowed_actions)
