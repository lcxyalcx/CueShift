"""Locations shared by experiment runners and independent replay checks."""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent

# The audit format identifies files by their original basename. Only the
# checkout layout changes. Continue hashing the bytes that ran the trial.
_SOURCES = {
    "setup_sky.py": ROOT,
    "free_experiment.py": ROOT,
    "engine.py": PACKAGE / "core",
    "challenges.py": PACKAGE / "core",
    "codex_vision.py": PACKAGE / "agents",
    "sky_robot.py": PACKAGE / "agents",
    "model_gateway.py": PACKAGE / "agents",
}
_FAMILIES = {
    "free": "free16",
    "hard": "hard16",
    "precision": "precision16",
    "stress": "stress",
}


def source_file(name: str) -> Path:
    """Resolve a source identifier without accepting arbitrary paths from a run."""
    if name in _SOURCES:
        return _SOURCES[name] / name
    prefix = name.partition("_")[0]
    if prefix not in _FAMILIES or "/" in name or "\\" in name or ":" in name:
        raise ValueError(f"Unknown experiment source: {name}")
    return PACKAGE / _FAMILIES[prefix] / name
