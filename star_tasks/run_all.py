# -*- coding: utf-8 -*-
"""Запускает базовую ЛР №3 и все три задания со звёздочкой.

Использование:
    python star_tasks/run_all.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SCRIPTS = [
    "main.py",
    "star_tasks/star1_formulations.py",
    "star_tasks/star2_stochastic.py",
    "star_tasks/star3_elastic.py",
]


def main():
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    for script in SCRIPTS:
        print(f"\n=== {script} ===")
        subprocess.run([sys.executable, "-X", "utf8", script],
                       cwd=BASE, env=env, check=True)
    print("\nГотово: базовая ЛР и три задания со звёздочкой пересчитаны.")


if __name__ == "__main__":
    main()
