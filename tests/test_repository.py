"""Repository checks that run without simulation dependencies."""

import re
import unittest
from urllib.parse import unquote, urlsplit

from cueshift.paths import ROOT, source_file


class RepositoryTests(unittest.TestCase):
    def test_document_links(self):
        docs = [
            *ROOT.glob("README*.md"),
            ROOT / "CONTRIBUTING.md",
            *(ROOT / "docs").glob("*.md"),
        ]
        for doc in docs:
            text = doc.read_text(encoding="utf-8")
            for ref in re.findall(r"\]\(([^)\s]+)\)", text):
                url = urlsplit(ref)
                if url.scheme or url.netloc or not url.path:
                    continue
                with self.subTest(doc=doc.name, link=ref):
                    path = (doc.parent / unquote(url.path)).resolve()
                    self.assertTrue(path.is_relative_to(ROOT) and path.exists(), ref)

    def test_audit_identifiers(self):
        # The runner, scorer and replay tools share these short source names.
        for package, names in (
            ("free16", ("free_route.py", "free_rules.json")),
            ("hard16", ("hard_common.py", "hard_runner.py")),
            ("precision16", ("precision_rules.json", "precision_confirm.json")),
            ("agents", ("codex_vision.py", "sky_robot.py", "model_gateway.py")),
            ("stress", ("stress_suite.py", "stress_fault.py")),
            ("core", ("engine.py", "challenges.py")),
        ):
            for name in names:
                expected = ROOT / "cueshift" / package / name
                self.assertEqual(source_file(name), expected)
                self.assertTrue(expected.is_file())
        for name in ("free_experiment.py", "setup_sky.py"):
            self.assertEqual(source_file(name), ROOT / name)
        for name in ("free_../../run.py", r"free_..\..\run.py", "../engine.py"):
            with self.assertRaises(ValueError):
                source_file(name)


if __name__ == "__main__":
    unittest.main()
