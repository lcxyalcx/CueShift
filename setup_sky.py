"""Install or verify the pinned Python bridge without launching desktop tools."""

import os
import subprocess
import tempfile
from pathlib import Path

COMMIT = "0876fdae4dce58795ec35f30c5226d8d6147c5e7"
REPOSITORY = "https://github.com/ThinkFlowLab/openSkydive.git"
BRIDGE = "bridge/openskydive_bridge"
DEFAULT = Path(__file__).resolve().parent / ".vendor" / "openSkydive"
SOURCE = Path(os.environ.get("CUESHIFT_SKY_SOURCE") or DEFAULT).expanduser().absolute()


def git(folder, *args):
    try:
        return subprocess.run(
            ["git", "-C", str(folder), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        ).stdout.strip()
    except FileNotFoundError as exc:
        raise RuntimeError("Install Git and make sure git is on PATH.") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"git {args[0]} failed in {folder}: {exc.stderr.strip()}"
        ) from exc


def check_source(folder=SOURCE):
    """Never repair a user checkout in place, even if it is on a different commit."""
    if not folder.exists():
        raise RuntimeError(f"Missing openSkydive at {folder}. Run python setup_sky.py.")
    if not folder.is_dir() or not (folder / ".git").exists():
        raise RuntimeError(
            f"Expected a Git checkout at {folder}. Choose a different CUESHIFT_SKY_SOURCE."
        )
    try:
        origin = git(folder, "config", "--local", "--get", "remote.origin.url")
    except RuntimeError as exc:
        raise RuntimeError(
            f"Cannot verify Git origin in {folder}. Expected {REPOSITORY}."
        ) from exc
    if origin.rstrip("/").removesuffix(".git").lower() not in {
        "https://github.com/thinkflowlab/openskydive",
        "git@github.com:thinkflowlab/openskydive",
        "ssh://git@github.com/thinkflowlab/openskydive",
    }:
        raise RuntimeError(f"Unexpected origin in {folder}. Expected {REPOSITORY}.")
    if git(folder, "rev-parse", "HEAD") != COMMIT:
        raise RuntimeError(
            f"Wrong openSkydive revision in {folder}. Expected {COMMIT}."
        )
    if git(folder, "status", "--porcelain", "--untracked-files=all", "--", BRIDGE):
        raise RuntimeError(f"Local changes in {folder / BRIDGE}. Use a clean checkout.")
    for module in ("__init__.py", "live_brain.py", "brain_port.py"):
        if not (folder / BRIDGE / module).is_file():
            raise RuntimeError(
                f"Missing {module} in {folder / BRIDGE}. Check sparse checkout settings."
            )


def setup():
    if not SOURCE.exists() and not SOURCE.is_symlink():
        SOURCE.parent.mkdir(parents=True, exist_ok=True)
        # Publish only a complete checkout. Failed fetches can be retried as-is.
        with tempfile.TemporaryDirectory(dir=SOURCE.parent) as temp:
            checkout = Path(temp) / "checkout"
            checkout.mkdir()
            git(checkout, "init", "--quiet")
            git(checkout, "remote", "add", "origin", REPOSITORY)
            git(checkout, "sparse-checkout", "set", "--cone", BRIDGE)
            git(checkout, "fetch", "--depth=1", "--filter=blob:none", "origin", COMMIT)
            git(checkout, "checkout", "--detach", COMMIT)
            check_source(checkout)
            if SOURCE.exists() or SOURCE.is_symlink():
                raise RuntimeError(
                    f"Destination appeared during setup: {SOURCE}. Rerun to verify it."
                )
            checkout.rename(SOURCE)
    check_source()
    print(f"Verified openSkydive {COMMIT} at {SOURCE}")


if __name__ == "__main__":
    try:
        setup()
    except (OSError, RuntimeError) as error:
        raise SystemExit(f"openSkydive setup failed: {error}") from error
