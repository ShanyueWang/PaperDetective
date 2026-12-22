"""Install only the runtime skill and a separate virtual environment. No user config changes."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = "paper-detective"
FILES = ("SKILL.md", "agents/openai.yaml", "scripts/*.py", "assets/*.md", "references/*.md")


def tree(root):
    return {p.relative_to(root): p for pattern in FILES for p in root.glob(pattern) if p.is_file()}


def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def install(home):
    source = ROOT / NAME
    target = home / "skills" / NAME
    env = home / "venvs" / NAME
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    expected = tree(source)
    if target.is_symlink() or (
        target.exists()
        and (
            not target.is_dir()
            or tree(target).keys() != expected.keys()
            or any(checksum(target / key) != checksum(src) for key, src in expected.items())
        )
    ):
        raise SystemExit(
            f"Different installation already exists at {target}. Preserved it. Compare before updating."
        )
    if env.is_symlink() or (env.exists() and not (env / "pyvenv.cfg").is_file()):
        raise SystemExit(f"Unrecognized environment at {env}. No changes made.")
    if not env.exists():
        env.parent.mkdir(parents=True, exist_ok=True)
        if shutil.which("uv"):
            subprocess.run(["uv", "venv", "--python", sys.executable, str(env)], check=True, timeout=120)
        else:
            venv.create(env, with_pip=True)
    check = [str(python), "-I", "-c", "import pymupdf,numpy,scipy,PIL,matplotlib"]
    if subprocess.run(check, capture_output=True, timeout=90).returncode:
        installer = (
            ["uv", "pip", "install", "--python", str(python)]
            if shutil.which("uv")
            else [str(python), "-m", "pip", "install"]
        )
        subprocess.run([*installer, "-r", str(ROOT / "requirements.txt")], check=True, timeout=600)
    subprocess.run(check, check=True, timeout=90)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".staging-", dir=target.parent) as tmp:
            staged = Path(tmp) / NAME
            for key, src in expected.items():
                dst = staged / key
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            if target.exists() or target.is_symlink():
                raise SystemExit(f"Another installation appeared at {target}. Preserving both sources.")
            staged.rename(target)
    if not all(checksum(target / path) == checksum(src) for path, src in expected.items()):
        raise RuntimeError("Installed file hash mismatch")
    entrypoints = [
        path for path in tree(target) if path.suffix == ".py" and not path.name.startswith("_")
    ]
    with tempfile.TemporaryDirectory(prefix="paper-detective-check-") as tmp:
        for path in sorted(entrypoints):
            subprocess.run(
                [str(python), "-B", str(target / path), "--help"],
                check=True,
                stdout=subprocess.DEVNULL,
                timeout=90,
                cwd=tmp,
            )
    print(f"Installed {len(expected)} runtime files at {target}")
    print(f"Checked {len(entrypoints)} entries with {python}")
    print("Open a new Codex conversation to discover $paper-detective.")


if __name__ == "__main__":
    if sys.version_info < (3, 10):
        raise SystemExit("Python 3.10+ required")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--home",
        type=Path,
        default=Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex"),
        help="Codex home, default $CODEX_HOME or ~/.codex",
    )
    opts = p.parse_args()
    install(opts.home.expanduser().resolve())
