"""Check paired planner selection without contacting models or starting a renderer."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import pair


class PairGatewayTests(unittest.TestCase):
    def setUp(self):
        self.run_pair = self.enterContext(patch.object(pair, "paired"))
        self.gateway = self.enterContext(patch.object(pair, "make_predictor"))
        self.chat = self.enterContext(patch.object(pair, "ChatVision"))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def test_providers_and_task_sets(self):
        root = "http://127.0.0.1:9000/v1"
        for provider, tasks, expected in (
            ("openai", ["--tasks", "Lift"], ["Lift"]),
            ("deepseek", ["--contrast"], list(pair.PROBES)),
            ("anthropic", ["--stress"], list(pair.STRESS)),
            ("gemini", [], ["Lift"]),
        ):
            with self.subTest(provider=provider):
                pair.main(
                    [
                        "--backend",
                        provider,
                        "--model",
                        "mock-vision",
                        "--base-url",
                        root,
                        "--seeds",
                        "42",
                        *tasks,
                    ]
                )
                self.gateway.assert_called_with(
                    provider,
                    "mock-vision",
                    base_url=root,
                    allowed_actions=pair.SCHEMA["properties"]["name"]["enum"],
                )
                self.assertEqual(
                    self.run_pair.call_args.args[1:],
                    (expected, [42], provider, self.gateway.return_value),
                )
        self.chat.assert_not_called()

    def test_preserves_existing_defaults(self):
        pair.main([])
        self.assertEqual(self.run_pair.call_args.args[-2:], ("codex-cli", pair.infer))
        pair.main(["--backend", "chat"])
        self.assertEqual(
            self.run_pair.call_args.args[-2:], ("chat", self.chat.return_value)
        )
        self.gateway.assert_not_called()

    def test_invalid_options_do_not_start_a_batch(self):
        for args in (
            ["--backend", "openai"],
            ["--backend", "gemini", "--model", " "],
            ["--backend", "chat", "--model", "unused"],
            ["--base-url", "https://example.invalid"],
        ):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                pair.main(args)
        self.gateway.assert_not_called()
        self.gateway.side_effect = ValueError("invalid API root")
        with self.assertRaises(SystemExit):
            pair.main(["--backend", "openai", "--model", "mock"])
        self.run_pair.assert_not_called()


if __name__ == "__main__":
    unittest.main()
