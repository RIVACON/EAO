from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    repo_root = Path(__file__).resolve().parent
    samples_script = repo_root / "doc" / "source" / "samples" / "run_notebook_samples.py"
    source_dir = repo_root / "doc" / "source"
    build_dir = repo_root / "doc" / "build"

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)
    )

    # (1) Run doc\source\samples\run_notebook_samples.py
    if not samples_script.is_file():
        print(f"Error: {samples_script} not found.", file=sys.stderr)
        return 1

    print(f"Running: {sys.executable} {samples_script}")
    rc = subprocess.run(
        [sys.executable, str(samples_script)],
        cwd=repo_root,
        env=env,
    ).returncode
    if rc != 0:
        print(f"run_notebook_samples.py failed (exit {rc}).", file=sys.stderr)
        return rc

    # (2) Build Sphinx documentation
    sphinx_cmd = [
        sys.executable,
        "-m",
        "sphinx",
        "-b",
        "html",
        str(source_dir),
        str(build_dir),
    ]
    print("Running:", " ".join(sphinx_cmd))
    rc = subprocess.run(sphinx_cmd, cwd=repo_root, env=env).returncode
    if rc == 0:
        print(f"Done. Sphinx output: {build_dir / 'index.html'}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
