"""Offline model transport contract. Never consult a real credential or API."""

import io
import json
import os
import subprocess
import sys
import unittest
import urllib.error
from unittest.mock import Mock, patch

from cueshift.agents import model_gateway as gateway

ACTION = {"name": "program", "args": ["xy 40 61", "close"], "evidence": "Blue block"}
TEXT = json.dumps(ACTION)
CHAT = {
    "model": "resolved",
    "usage": {"prompt_tokens": 9, "completion_tokens": 4},
    "choices": [{"message": {"content": TEXT}}],
}


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.open = self.enterContext(
            patch("cueshift.agents.model_gateway.urllib.request.OpenerDirector.open")
        )

    def reply(self, data):
        self.open.return_value = io.BytesIO(json.dumps(data).encode())

    def test_http_protocols(self):
        for provider, env_key, endpoint in [
            ("openai", "OPENAI_API_KEY", "https://api.openai.com/v1/chat/completions"),
            (
                "deepseek",
                "DEEPSEEK_API_KEY",
                "https://api.deepseek.com/chat/completions",
            ),
            ("anthropic", "ANTHROPIC_API_KEY", "https://api.anthropic.com/v1/messages"),
            (
                "gemini",
                "GEMINI_API_KEY",
                "https://generativelanguage.googleapis.com/v1beta/models/alias:generateContent",
            ),
        ]:
            with self.subTest(provider=provider):
                os.environ[env_key] = "mock-credential"
                predict = gateway.make_predictor(provider, "alias", timeout=7)
                if provider == "anthropic":
                    self.reply(
                        {
                            "model": "resolved",
                            "usage": {"input_tokens": 9, "output_tokens": 4},
                            "content": [{"type": "text", "text": TEXT}],
                        }
                    )
                elif provider == "gemini":
                    parts = [{"thought": True, "text": "hidden"}, {"text": TEXT}]
                    self.reply(
                        {
                            "modelVersion": "resolved",
                            "usageMetadata": {
                                "promptTokenCount": 9,
                                "candidatesTokenCount": 4,
                            },
                            "candidates": [{"content": {"parts": parts}}],
                        }
                    )
                else:
                    self.reply(CHAT)
                action, meta = predict("robot prompt", b"png")
                self.assertEqual(action, ACTION)
                self.assertEqual(
                    meta,
                    {
                        "provider": provider,
                        "requested_model": "alias",
                        "actual_model": "resolved",
                        "input_tokens": 9,
                        "output_tokens": 4,
                    },
                )
                self.assertEqual(
                    (predict.requested, predict.actual), ("alias", "resolved")
                )
                (req,) = self.open.call_args.args
                self.assertEqual(self.open.call_args.kwargs["timeout"], 7)
                self.assertEqual(req.full_url, endpoint)
                self.assertNotIn(b"mock-credential", req.data)
                body = json.loads(req.data)
                if provider == "gemini":
                    self.assertEqual(
                        req.get_header("X-goog-api-key"), "mock-credential"
                    )
                    text, image = body["contents"][0]["parts"]
                    self.assertEqual(
                        image["inlineData"], {"mimeType": "image/png", "data": "cG5n"}
                    )
                else:
                    self.assertEqual(body["model"], "alias")
                    text, image = body["messages"][0]["content"]
                    if provider == "anthropic":
                        self.assertEqual(req.get_header("X-api-key"), "mock-credential")
                        self.assertEqual(image["source"]["data"], "cG5n")
                    else:
                        self.assertEqual(
                            req.get_header("Authorization"), "Bearer mock-credential"
                        )
                        self.assertEqual(
                            image["image_url"]["url"], "data:image/png;base64,cG5n"
                        )
                self.assertIn("robot prompt", text["text"])
                del os.environ[env_key]

    def test_custom_root_credentials(self):
        os.environ["OPENAI_API_KEY"] = "official"
        predict = gateway.make_predictor(
            "openai", "alias", base_url="http://127.0.0.1:8000/v1/"
        )
        self.reply(CHAT)
        predict("x", b"png")
        (req,) = self.open.call_args.args
        self.assertEqual(req.full_url, "http://127.0.0.1:8000/v1/chat/completions")
        self.assertIsNone(req.get_header("Authorization"))
        os.environ["ROBOT_API_KEY"] = "custom"
        self.reply(CHAT)
        predict("x", b"png")
        (req,) = self.open.call_args.args
        self.assertEqual(req.get_header("Authorization"), "Bearer custom")
        self.assertIsNone(
            gateway._NoRedirect().redirect_request(
                req, None, 307, "", {}, "https://example.org"
            )
        )

    def test_invalid_config(self):
        for root in [
            "http://example.org",
            "https://x@y",
            "https://api.com?key=foo",
            "ftp://localhost:80",
            "file:///tmp",
            "",
        ]:
            with self.subTest(root=root), self.assertRaises(ValueError):
                gateway.make_predictor("openai", "m", base_url=root)
        with self.assertRaises(ValueError):
            gateway.make_predictor("gemini", "alias?key=bad")
        with self.assertRaises(ValueError):
            gateway.make_predictor("openai")
        with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
            gateway.make_predictor("openai", "alias")("prompt", b"png")
        self.open.assert_not_called()

    def test_bad_actions(self):
        predict = gateway.make_predictor(
            "deepseek", "alias", allowed_actions=["program", "finish"]
        )
        os.environ["DEEPSEEK_API_KEY"] = "test"
        for value in [
            TEXT + TEXT,
            "not-json",
            "{}",
            TEXT.replace("program", "unknown"),
            TEXT.replace("program", "finish"),
            TEXT.replace('"name":', '"name": "extra", "name":'),
            *[
                json.dumps(ACTION | {"args": arg})
                for arg in ({"x": 0}, [True], [None], [float("nan")], [float("inf")])
            ],
        ]:
            self.reply({"choices": [{"message": {"content": value}}]})
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                predict("x", b"png")
        self.reply({"choices": CHAT["choices"] * 2})
        with self.assertRaises(RuntimeError):
            predict("x", b"png")

    def test_no_credentials_in_errors(self):
        os.environ["OPENAI_API_KEY"] = "mock-secret"
        predict = gateway.make_predictor("openai", "alias")
        for exc in [
            urllib.error.HTTPError(
                "url", 401, "mock-secret", {}, io.BytesIO(b"mock-secret")
            ),
            TimeoutError("mock-secret"),
        ]:
            self.open.side_effect = exc
            with self.assertRaises(RuntimeError) as error:
                predict("x", b"png")
            self.assertNotIn("mock-secret", str(error.exception))

    def test_codex_cli(self):
        cv = Mock(MODEL="cli-model")
        cv.infer.return_value = (ACTION, {"input_tokens": 17})
        with patch.dict(sys.modules, {"cueshift.agents.codex_vision": cv}):
            with self.assertRaises(ValueError):
                gateway.make_predictor("codex-cli", "other-model")
            predict = gateway.make_predictor("codex-cli")
            action, meta = predict("x", b"png")
            cv.infer.assert_called_once_with("x", b"png")
            self.assertEqual(action, ACTION)
            self.assertEqual(meta["requested_model"], "cli-model")
            self.assertIsNone(meta["actual_model"])
            self.assertEqual(meta["input_tokens"], 17)
            cv.infer.side_effect = subprocess.TimeoutExpired("cli", 2)
            with self.assertRaises(RuntimeError):
                predict("x", b"png")
            self.open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
