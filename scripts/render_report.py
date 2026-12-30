#!/usr/bin/env python3
"""Render Quarto report using the active Pixi Python interpreter."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys


def main() -> None:
    env = dict(os.environ)
    env["QUARTO_PYTHON"] = sys.executable
    quarto_bin = shutil.which("quarto") or "quarto"
    subprocess.run([quarto_bin, "render", "reports/report.qmd", *sys.argv[1:]], check=True, env=env)


if __name__ == "__main__":
    main()
