# -*- coding: utf-8 -*-
"""Общие функции для заданий со звёздочкой к ЛР №3.

Модуль намеренно не содержит моделей: только загрузка данных, запуск
HiGHS с перехватом лога и разбор лога. Это позволяет каждому заданию
оставаться самостоятельным скриптом.
"""

from __future__ import annotations

import csv
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import main as lab  # noqa: E402  (путь добавлен выше)

OUT = BASE / "results"
OUT.mkdir(parents=True, exist_ok=True)


def load_lab3():
    """Возвращает данные ЛР №3 в удобном для моделей виде."""
    candidates, clients, costs, params = lab.load_data()
    fixed, cap, demand, costs = lab.arrays(candidates, clients, costs)
    return candidates, clients, costs, params, fixed, cap, demand


def write_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def solve_milp_capture(c, A_ub, b_ub, A_eq, b_eq, integrality, lb, ub,
                       disp=False):
    """Решает MILP через HiGHS и (при disp=True) возвращает лог солвера."""
    constraints = []
    if A_ub is not None and len(A_ub):
        constraints.append(LinearConstraint(np.asarray(A_ub), -np.inf,
                                            np.asarray(b_ub)))
    if A_eq is not None and len(A_eq):
        constraints.append(LinearConstraint(np.asarray(A_eq), np.asarray(b_eq),
                                            np.asarray(b_eq)))
    args = dict(constraints=constraints, integrality=integrality,
                bounds=Bounds(lb, ub))
    if not disp:
        # HiGHS пишет часть предупреждений в stderr даже без disp; гасим их.
        old_err = os.dup(2)
        devnull = open(os.devnull, "w")
        os.dup2(devnull.fileno(), 2)
        try:
            res = milp(c, **args)
        finally:
            sys.stderr.flush()
            os.dup2(old_err, 2)
            os.close(old_err)
            devnull.close()
        return res, ""

    old_out = os.dup(1)
    old_err = os.dup(2)
    tmp = tempfile.TemporaryFile(mode="w+b")
    os.dup2(tmp.fileno(), 1)
    os.dup2(tmp.fileno(), 2)
    try:
        res = milp(c, options={"disp": True}, **args)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(old_out, 1)
        os.dup2(old_err, 2)
        os.close(old_out)
        os.close(old_err)
        tmp.seek(0)
        log = tmp.read().decode("utf-8", errors="replace")
        tmp.close()
    return res, log


def parse_highs_log(log: str) -> dict:
    """Извлекает из лога HiGHS ключевые метрики ветвления."""
    out = {}
    patterns = {
        "status": r"Status\s+(\w+)",
        "primal_bound": r"Primal bound\s+([-\d.eE+]+)",
        "dual_bound": r"Dual bound\s+([-\d.eE+]+)",
        "gap_percent": r"Gap\s+([\d.]+)%",
        "nodes": r"^\s*Nodes\s+(\d+)\s*$",
        "lp_iterations": r"LP iterations\s+(\d+)",
        "timing": r"Timing\s+([\d.]+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, log, re.M)
        if not m:
            continue
        val = m.group(1)
        if key in ("nodes", "lp_iterations"):
            out[key] = int(val)
        elif key in ("primal_bound", "dual_bound", "gap_percent", "timing"):
            out[key] = float(val)
        else:
            out[key] = val
    return out


def solver_metrics(res, log: str) -> dict:
    """Метрики из объекта результата, с запасным разбором лога."""
    parsed = parse_highs_log(log)
    metrics = {
        "nodes": getattr(res, "mip_node_count", None),
        "lp_iterations": getattr(res, "nit", None),
        "gap_percent": getattr(res, "mip_gap", None),
    }
    if metrics["nodes"] is None:
        metrics["nodes"] = parsed.get("nodes")
    if metrics["lp_iterations"] is None:
        metrics["lp_iterations"] = parsed.get("lp_iterations")
    if metrics["gap_percent"] is None:
        metrics["gap_percent"] = parsed.get("gap_percent")
    metrics["solver_time"] = parsed.get("timing")
    return metrics


def fmt(value, digits=3):
    """Аккуратное форматирование для CSV/Markdown."""
    if value is None:
        return ""
    if isinstance(value, float):
        if not np.isfinite(value):
            return ""
        if abs(value) < 1e-12:
            value = 0.0
        return f"{value:.{digits}f}"
    return str(value)
