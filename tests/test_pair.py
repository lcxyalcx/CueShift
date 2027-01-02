"""No network access: validate both arms and their API image contract."""

import base64
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from audit_contrast import verify
from cueshift.reports.compare_modes import compare, totals
from pair import ChatVision, paired


def test_pair():
    calls = []

    def mock_chat(messages):
        text, img = messages[1]["content"]
        packet = text["text"]
        assert not any(
            token in packet for token in ("cube_pos", "reward", "objects", "success")
        )
        assert base64.b64decode(img["image_url"]["url"].split(",")[1]).startswith(
            b"\x89PNG"
        )
        history = json.loads(packet[packet.index('{"turn":') :])["history"]
        action = (
            {"name": "query_depth", "args": [151, 151], "evidence": "pixel"}
            if not history
            else {"name": "finish", "args": [], "evidence": "checked"}
        )
        calls.append(action)
        return {
            "model": "mock-vision-v1",
            "choices": [{"message": {"content": json.dumps(action)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 30},
        }

    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.dict(
            os.environ,
            {"ROBOT_API_URL": "https://example.invalid", "ROBOT_MODEL": "mock-vision"},
        ),
        patch("pair.direct", mock_chat),
    ):
        root = Path(tmp)
        paired(root, ["Lift"], [17], "chat", ChatVision())
        verify(root)
        summary = json.loads((root / "comparison.json").read_text())
        assert len(calls) == 5
        assert [r["calls"] for r in summary["runs"]] == [2, 3]
        assert summary["pairs"][0]["opensky_minus_direct"]["calls"] == 1
        assert [r["brain_reviews"] for r in summary["runs"]] == [0, 1]
        assert not any(r["success"] for r in summary["runs"])
        assert all(r["model"] == "mock-vision-v1" for r in summary["runs"])
        assert [r["tokens"]["input_tokens"] for r in summary["totals"]] == [200, 300]
        assert (root / "comparison.html").is_file()
        a, b = summary["runs"]
        for bad in [
            dict(b, model="other-model"),
            dict(b, first_image_sha256="changed"),
            dict(b, decision_budget=10),
            dict(b, responses=2),
            dict(b, finished=False, reason="transport error"),
        ]:
            assert not totals([a, bad], compare([a, bad]))
        print(
            "OK matched API, image transport, no score feedback, finish review and paired report"
        )


if __name__ == "__main__":
    test_pair()
