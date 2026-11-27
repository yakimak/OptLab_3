# -*- coding: utf-8 -*-
"""Задание со звёздочкой №1 (п. 6 методички).

Сравнение трёх MILP-формулировок одной задачи размещения складов:
    * weak      — агрегированная связка sum_j x_ij <= q_i y_i;
    * oversized — та же связка, но с завышенным big-M = 10 q_i;
    * strong    — индивидуальные связки x_ij <= d_j y_i.

Сравниваются:
    * значение LP-релаксации и интегральный зазор;
    * число узлов ветвления, LP-итерации и время решения MILP;
    * корректность: все формулировки дают один и тот же MILP-оптимум.

Запуск:
    python star_tasks/star1_formulations.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from star_tasks.common import (  # noqa: E402
    OUT, fmt, load_lab3, solve_milp_capture, solver_metrics, write_csv,
)
import main as lab  # noqa: E402


FORMULATIONS = [
    ("weak", "weak", 1.0),
    ("oversized", "oversized", 10.0),
    ("strong", "strong", 1.0),
]


def build_formulation(costs, fixed, cap, demand, kind="strong",
                      big_m_factor=1.0):
    """Строит MILP в одном из трёх вариантов big-M-связок."""
    n, m = costs.shape
    N = n * m
    A_ub, b_ub = [], []

    # Реальная мощность склада: sum_j x_ij <= q_i.
    for i in range(n):
        row = np.zeros(N + n)
        row[i * m:(i + 1) * m] = 1.0
        A_ub.append(row)
        b_ub.append(cap[i])

    # Агрегированная связка: sum_j x_ij <= M_i y_i.
    factor = big_m_factor if kind == "oversized" else 1.0
    for i in range(n):
        row = np.zeros(N + n)
        row[i * m:(i + 1) * m] = 1.0
        row[N + i] = -cap[i] * factor
        A_ub.append(row)
        b_ub.append(0.0)

    if kind == "strong":
        # Сильная формулировка: дополнительно x_ij <= d_j y_i.
        for i in range(n):
            for j in range(m):
                row = np.zeros(N + n)
                row[i * m + j] = 1.0
                row[N + i] = -demand[j]
                A_ub.append(row)
                b_ub.append(0.0)

    A_eq, b_eq = [], []
    for j in range(m):
        row = np.zeros(N + n)
        row[j:N:m] = 1.0
        A_eq.append(row)
        b_eq.append(demand[j])

    c_obj = np.concatenate([costs.flatten(), fixed])
    integrality = np.concatenate([np.zeros(N), np.ones(n)])
    lb = np.zeros(N + n)
    ub = np.concatenate([np.full(N, np.inf), np.ones(n)])
    return (np.array(A_ub), np.array(b_ub), np.array(A_eq), np.array(b_eq),
            c_obj, integrality, lb, ub)


def solve_lp(costs, fixed, cap, demand, kind, big_m_factor=1.0):
    A_ub, b_ub, A_eq, b_eq, c_obj, _, lb, ub = build_formulation(
        costs, fixed, cap, demand, kind, big_m_factor)
    return linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                   bounds=list(zip(lb, ub)), method="highs")


def solve_milp(costs, fixed, cap, demand, kind, big_m_factor=1.0,
               disp=False):
    A_ub, b_ub, A_eq, b_eq, c_obj, integrality, lb, ub = build_formulation(
        costs, fixed, cap, demand, kind, big_m_factor)
    return solve_milp_capture(c_obj, A_ub, b_ub, A_eq, b_eq, integrality,
                              lb, ub, disp=disp)


def median_time(costs, fixed, cap, demand, kind, big_m_factor=1.0,
                repeats=3):
    times = []
    last = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        last = solve_milp(costs, fixed, cap, demand, kind, big_m_factor)[0]
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), last


def run_instance(name, costs, fixed, cap, demand, save_log=False):
    n, m = costs.shape
    rows = []
    logs = []
    for label, kind, factor in FORMULATIONS:
        lp = solve_lp(costs, fixed, cap, demand, kind, factor)
        t_med, _ = median_time(costs, fixed, cap, demand, kind, factor)
        # disp=True нужен для метрик ветвления; вывод перехватывается.
        res, log = solve_milp(costs, fixed, cap, demand, kind, factor,
                              disp=True)
        if not res.success:
            raise RuntimeError(f"{name}/{label}: MILP не решён: {res.message}")
        ver = lab.verify_milp(res, costs, fixed, cap, demand)
        metrics = solver_metrics(res, log)
        gap = (float(res.fun) - float(lp.fun)) / float(res.fun) * 100.0
        rows.append({
            "instance": name,
            "n_candidates": n,
            "n_clients": m,
            "formulation": label,
            "lp_objective": float(lp.fun),
            "milp_objective": float(res.fun),
            "gap_percent": float(gap),
            "time_sec_median": t_med,
            "nodes": metrics["nodes"],
            "lp_iterations": metrics["lp_iterations"],
            "max_demand_violation": ver["max_demand_violation"],
            "max_capacity_violation": ver["max_capacity_violation"],
            "max_binary_violation": ver["max_binary_violation"],
            "status": int(res.status),
        })
        logs.append((label, log))
    return rows, logs


def plot_results(summary, path):
    labels = [r["formulation"] for r in summary]
    gaps = [r["mean_gap_percent"] for r in summary]
    nodes = [r["mean_nodes"] for r in summary]
    times = [r["mean_time_sec"] for r in summary]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    colors = ["#95A5A6", "#E67E22", "#27AE60"]

    axes[0].bar(labels, gaps, color=colors, alpha=0.9)
    for i, v in enumerate(gaps):
        axes[0].text(i, v + 0.03, f"{v:.2f}%", ha="center", fontsize=9)
    axes[0].set_title("Средний зазор LP-релаксации")
    axes[0].set_ylabel("gap, %")
    axes[0].grid(alpha=0.3, axis="y")

    axes[1].bar(labels, nodes, color=colors, alpha=0.9)
    for i, v in enumerate(nodes):
        axes[1].text(i, v + 0.05, f"{v:.1f}", ha="center", fontsize=9)
    axes[1].set_title("Среднее число узлов ветвления")
    axes[1].set_ylabel("узлы")
    axes[1].grid(alpha=0.3, axis="y")

    axes[2].bar(labels, times, color=colors, alpha=0.9)
    for i, v in enumerate(times):
        axes[2].text(i, v + 0.0005, f"{v:.4f}", ha="center", fontsize=9)
    axes[2].set_title("Среднее время MILP")
    axes[2].set_ylabel("секунды")
    axes[2].grid(alpha=0.3, axis="y")

    fig.suptitle("Задание со звёздочкой №1: сила big-M-формулировок",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def main():
    candidates, clients, costs, params, fixed, cap, demand = load_lab3()
    all_rows = []
    base_logs = []

    # Базовый экземпляр варианта.
    rows, logs = run_instance("base_6x8", costs, fixed, cap, demand,
                              save_log=True)
    all_rows.extend(rows)
    base_logs = logs

    # 10 случайных экземпляров: больше бинарных переменных и ветвления.
    for k in range(10):
        costs_k, fixed_k, cap_k, demand_k = lab.random_instance(
            10, 20, 40000 + k)
        rows_k, _ = run_instance(f"random_10x20_{k + 1:02d}",
                                 costs_k, fixed_k, cap_k, demand_k,
                                 save_log=False)
        all_rows.extend(rows_k)

    # Сводка по формулировкам.
    instances = sorted({r["instance"] for r in all_rows})
    max_obj_diff = 0.0
    for inst in instances:
        vals = [r["milp_objective"] for r in all_rows if r["instance"] == inst]
        max_obj_diff = max(max_obj_diff, max(vals) - min(vals))

    summary = []
    for label, _, _ in FORMULATIONS:
        subset = [r for r in all_rows if r["formulation"] == label]
        summary.append({
            "formulation": label,
            "mean_gap_percent": float(np.mean([r["gap_percent"] for r in subset])),
            "mean_nodes": float(np.mean([r["nodes"] for r in subset
                                         if r["nodes"] is not None])),
            "mean_lp_iterations": float(np.mean([r["lp_iterations"] for r in subset
                                                 if r["lp_iterations"] is not None])),
            "mean_time_sec": float(np.mean([r["time_sec_median"] for r in subset])),
            "max_objective_diff": float(max_obj_diff),
        })

    # CSV с построчными результатами.
    write_csv(
        OUT / "star1_formulations.csv",
        ["instance", "n_candidates", "n_clients", "formulation",
         "lp_objective", "milp_objective", "gap_percent", "time_sec_median",
         "nodes", "lp_iterations", "max_demand_violation",
         "max_capacity_violation", "max_binary_violation", "status"],
        [[r["instance"], r["n_candidates"], r["n_clients"], r["formulation"],
          fmt(r["lp_objective"]), fmt(r["milp_objective"]),
          fmt(r["gap_percent"]), fmt(r["time_sec_median"], 6),
          r["nodes"], r["lp_iterations"],
          fmt(r["max_demand_violation"], 9),
          fmt(r["max_capacity_violation"], 9),
          fmt(r["max_binary_violation"], 9), r["status"]]
         for r in all_rows],
    )

    # Сводная таблица.
    write_csv(
        OUT / "star1_summary.csv",
        ["formulation", "mean_gap_percent", "mean_nodes",
         "mean_lp_iterations", "mean_time_sec", "max_objective_diff"],
        [[r["formulation"], fmt(r["mean_gap_percent"]), fmt(r["mean_nodes"]),
          fmt(r["mean_lp_iterations"]), fmt(r["mean_time_sec"], 6),
          fmt(r["max_objective_diff"], 9)]
         for r in summary],
    )

    # Лог базового экземпляра: три формулировки в одном файле.
    with open(OUT / "star1_solver.log", "w", encoding="utf-8") as f:
        f.write("Задание со звёздочкой №1: логи HiGHS, базовый экземпляр 6x8\n")
        for label, log in base_logs:
            f.write("\n" + "=" * 78 + f"\nФормулировка: {label}\n" + "=" * 78 + "\n")
            f.write(log)
            f.write("\n")

    plot_results(summary, OUT / "star1_formulations.png")

    # Проверка: все три формулировки дают один MILP-оптимум.
    for inst in sorted({r["instance"] for r in all_rows}):
        vals = [r["milp_objective"] for r in all_rows if r["instance"] == inst]
        if max(vals) - min(vals) > 1e-5:
            raise RuntimeError(f"Формулировки дали разные оптимумы: {inst}: {vals}")

    print("star1: готово")
    for r in summary:
        print(f"  {r['formulation']:<10} gap={r['mean_gap_percent']:.2f}% "
              f"nodes={r['mean_nodes']:.1f} "
              f"time={r['mean_time_sec']:.4f}s")


if __name__ == "__main__":
    main()
