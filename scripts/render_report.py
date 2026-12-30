#!/usr/bin/env python3
"""Render Quarto report using the active Pixi Python interpreter."""

from __future__ import annotations

import os
import subprocess
import sys


def main() -> None:
    env = dict(os.environ)
    env["QUARTO_PYTHON"] = sys.executable
    subprocess.run(["quarto", "render", "reports/report.qmd"], check=True, env=env)


if __name__ == "__main__":
    main()
