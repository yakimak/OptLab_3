# -*- coding: utf-8 -*-
"""Задание со звёздочкой №3 (п. 3 методички).

Эластичный фильтр для диагностики несовместимости стрессового сценария:
спрос +30 %, кандидат C1 недоступен.

Реализованы три шага:
    1. min_unmet — минимальный суммарный дефицит спроса (эластичный фильтр
       только по ограничениям спроса);
    2. min_cost  — cheapest-решение с тем же минимальным дефицитом
       (лексикографический эластичный фильтр);
    3. recovery  — минимальная стоимость восстановления допустимости за счёт
       расширения мощностей открытых складов.

Запуск:
    python star_tasks/star3_elastic.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from star_tasks.common import (  # noqa: E402
    OUT, fmt, load_lab3, solve_milp_capture, solver_metrics, write_csv,
)
import main as lab  # noqa: E402


STRESS_FACTOR = 1.30
UNAVAILABLE = [0]  # C1
EXPANSION_COST = 10.0  # тыс. руб. за единицу дополнительной мощности
RECOVERY_PENALTY = 1e6  # штраф за неудовлетворённый спрос в recovery


def build_demand_elastic(costs, fixed, cap, demand, availability,
                         min_unmet=None, tol=1e-6):
    """Эластичный фильтр только по спросу.

    Если min_unmet=None — минимизируется суммарный дефицит.
    Иначе — минимизируется исходная стоимость при ограничении
    sum_j u_j <= min_unmet + tol.
    """
    n, m = costs.shape
    N = n * m
    total = N + n + m
    A_ub, b_ub = [], []

    # Мощность: sum_j x_ij <= cap_i y_i.
    for i in range(n):
        row = np.zeros(total)
        row[i * m:(i + 1) * m] = 1.0
        row[N + i] = -cap[i]
        A_ub.append(row)
        b_ub.append(0.0)

    # Ограничение на суммарный дефицит для второго шага.
    if min_unmet is not None:
        row = np.zeros(total)
        row[N + n:] = 1.0
        A_ub.append(row)
        b_ub.append(min_unmet + tol)

    A_eq, b_eq = [], []
    for j in range(m):
        row = np.zeros(total)
        row[j:N:m] = 1.0
        row[N + n + j] = 1.0
        A_eq.append(row)
        b_eq.append(demand[j])

    c_obj = np.zeros(total)
    if min_unmet is None:
        c_obj[N + n:] = 1.0
    else:
        c_obj[:N] = costs.flatten()
        c_obj[N:N + n] = fixed

    integrality = np.zeros(total)
    integrality[N:N + n] = 1.0
    lb = np.zeros(total)
    ub = np.full(total, np.inf)
    ub[N:N + n] = 1.0
    for i in availability:
        ub[N + i] = 0.0

    return (np.array(A_ub), np.array(b_ub), np.array(A_eq), np.array(b_eq),
            c_obj, integrality, lb, ub)


def extract_demand_elastic(res, n, m):
    N = n * m
    x = res.x[:N].reshape(n, m)
    y = res.x[N:N + n]
    u = res.x[N + n:N + n + m]
    return x, y, u


def verify_demand_elastic(res, costs, fixed, cap, demand, n, m, tol=1e-6):
    x, y, u = extract_demand_elastic(res, n, m)
    demand_violation = float(np.max(np.abs(x.sum(axis=0) + u - demand)))
    capacity_violation = float(np.max(np.maximum(0.0, x.sum(axis=1) - cap * y)))
    binary_violation = float(np.max(np.minimum(np.abs(y), np.abs(1.0 - y))))
    objective = float(np.sum(costs * x) + fixed @ y)
    return {
        "x": x, "y": y, "u": u,
        "demand_violation": demand_violation,
        "capacity_violation": capacity_violation,
        "binary_violation": binary_violation,
        "objective": objective,
        "total_unmet": float(u.sum()),
        "opened": [i for i in range(n) if y[i] > 0.5],
    }


def build_recovery(costs, fixed, cap, demand, availability,
                   expansion_cost=EXPANSION_COST,
                   penalty=RECOVERY_PENALTY):
    """Восстановление допустимости: x, y, v (расширение), u (аварийный дефицит)."""
    n, m = costs.shape
    N = n * m
    total = N + 2 * n + m
    A_ub, b_ub = [], []

    # Мощность с расширением: sum_j x_ij <= cap_i y_i + v_i.
    for i in range(n):
        row = np.zeros(total)
        row[i * m:(i + 1) * m] = 1.0
        row[N + i] = -cap[i]
        row[N + n + i] = -1.0
        A_ub.append(row)
        b_ub.append(0.0)

    # Расширять можно только открытый склад: v_i <= cap_i y_i.
    for i in range(n):
        row = np.zeros(total)
        row[N + n + i] = 1.0
        row[N + i] = -cap[i]
        A_ub.append(row)
        b_ub.append(0.0)

    A_eq, b_eq = [], []
    for j in range(m):
        row = np.zeros(total)
        row[j:N:m] = 1.0
        row[N + 2 * n + j] = 1.0
        A_eq.append(row)
        b_eq.append(demand[j])

    c_obj = np.zeros(total)
    c_obj[:N] = costs.flatten()
    c_obj[N:N + n] = fixed
    c_obj[N + n:N + 2 * n] = expansion_cost
    c_obj[N + 2 * n:] = penalty

    integrality = np.zeros(total)
    integrality[N:N + n] = 1.0
    lb = np.zeros(total)
    ub = np.full(total, np.inf)
    ub[N:N + n] = 1.0
    for i in availability:
        ub[N + i] = 0.0

    return (np.array(A_ub), np.array(b_ub), np.array(A_eq), np.array(b_eq),
            c_obj, integrality, lb, ub)


def extract_recovery(res, n, m):
    N = n * m
    x = res.x[:N].reshape(n, m)
    y = res.x[N:N + n]
    v = res.x[N + n:N + 2 * n]
    u = res.x[N + 2 * n:N + 2 * n + m]
    return x, y, v, u


def verify_recovery(res, costs, fixed, cap, demand, n, m,
                    expansion_cost=EXPANSION_COST, tol=1e-6):
    x, y, v, u = extract_recovery(res, n, m)
    demand_violation = float(np.max(np.abs(x.sum(axis=0) + u - demand)))
    capacity_violation = float(np.max(np.maximum(
        0.0, x.sum(axis=1) - cap * y - v)))
    expansion_violation = float(np.max(np.maximum(0.0, v - cap * y)))
    binary_violation = float(np.max(np.minimum(np.abs(y), np.abs(1.0 - y))))
    objective = float(np.sum(costs * x) + fixed @ y + expansion_cost * v.sum())
    return {
        "x": x, "y": y, "v": v, "u": u,
        "demand_violation": demand_violation,
        "capacity_violation": capacity_violation,
        "expansion_violation": expansion_violation,
        "binary_violation": binary_violation,
        "objective": objective,
        "total_unmet": float(u.sum()),
        "total_expansion": float(v.sum()),
        "opened": [i for i in range(n) if y[i] > 0.5],
    }


def plot_results(candidates, clients, demand, demand_only, recovery, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    names = [c["name"].replace("Клиент ", "") for c in clients]
    unmet = demand_only["u"]
    axes[0].bar(names, unmet, color="#C0392B", alpha=0.85)
    for i, v in enumerate(unmet):
        if v > 1e-6:
            axes[0].text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=8)
    axes[0].set_title("Минимальный дефицит по клиентам\n(эластичный фильтр, 53 ед.)")
    axes[0].set_ylabel("недопоставка, ед.")
    axes[0].grid(alpha=0.3, axis="y")

    names = [c["name"].replace("Кандидат ", "") for c in candidates]
    expansion = recovery["v"]
    colors = ["#27AE60" if recovery["y"][i] > 0.5 else "#D5D8DC"
              for i in range(len(candidates))]
    axes[1].bar(names, expansion, color=colors, alpha=0.9)
    for i, v in enumerate(expansion):
        if v > 1e-6:
            axes[1].text(i, v + 0.8, f"{v:.1f}", ha="center", fontsize=8)
    axes[1].set_title("План восстановления: расширение мощностей\n(зелёные — склады открыты)")
    axes[1].set_ylabel("доп. мощность, ед.")
    axes[1].grid(alpha=0.3, axis="y")

    fig.suptitle("Задание со звёздочкой №3: эластичный фильтр и восстановление",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def main():
    candidates, clients, costs, params, fixed, cap, demand = load_lab3()
    n, m = costs.shape
    demand_stress = demand * STRESS_FACTOR

    # Шаг 1: минимальный суммарный дефицит.
    A_ub, b_ub, A_eq, b_eq, c_obj, integrality, lb, ub = build_demand_elastic(
        costs, fixed, cap, demand_stress, UNAVAILABLE, min_unmet=None)
    res_min, log_min = solve_milp_capture(c_obj, A_ub, b_ub, A_eq, b_eq,
                                          integrality, lb, ub, disp=True)
    if not res_min.success:
        raise RuntimeError(f"min_unmet не решён: {res_min.message}")
    ver_min = verify_demand_elastic(res_min, costs, fixed, cap, demand_stress,
                                    n, m)
    min_unmet = ver_min["total_unmet"]

    # Шаг 2: минимальная стоимость при том же дефиците.
    A_ub, b_ub, A_eq, b_eq, c_obj, integrality, lb, ub = build_demand_elastic(
        costs, fixed, cap, demand_stress, UNAVAILABLE, min_unmet=min_unmet)
    res_cost, log_cost = solve_milp_capture(c_obj, A_ub, b_ub, A_eq, b_eq,
                                            integrality, lb, ub, disp=True)
    if not res_cost.success:
        raise RuntimeError(f"min_cost не решён: {res_cost.message}")
    ver_cost = verify_demand_elastic(res_cost, costs, fixed, cap, demand_stress,
                                     n, m)

    # Шаг 3: восстановление допустимости за счёт расширения.
    A_ub, b_ub, A_eq, b_eq, c_obj, integrality, lb, ub = build_recovery(
        costs, fixed, cap, demand_stress, UNAVAILABLE)
    res_rec, log_rec = solve_milp_capture(c_obj, A_ub, b_ub, A_eq, b_eq,
                                          integrality, lb, ub, disp=True)
    if not res_rec.success:
        raise RuntimeError(f"recovery не решён: {res_rec.message}")
    ver_rec = verify_recovery(res_rec, costs, fixed, cap, demand_stress, n, m)

    # CSV: дефицит по клиентам.
    unmet_rows = []
    for j, cl in enumerate(clients):
        unmet_rows.append([
            cl["name"], fmt(demand_stress[j], 2),
            fmt(float(ver_min["x"][:, j].sum()), 3),
            fmt(float(ver_min["u"][j]), 3),
            fmt(float(ver_cost["x"][:, j].sum()), 3),
            fmt(float(ver_cost["u"][j]), 3),
            fmt(float(ver_rec["x"][:, j].sum()), 3),
            fmt(float(ver_rec["u"][j]), 3),
        ])
    write_csv(
        OUT / "star3_unmet.csv",
        ["client", "demand_stress", "delivered_min_unmet", "unmet_min_unmet",
         "delivered_min_cost", "unmet_min_cost", "delivered_recovery",
         "unmet_recovery"],
        unmet_rows,
    )

    # CSV: план расширения.
    expansion_rows = []
    for i, c in enumerate(candidates):
        expansion_rows.append([
            c["name"], fmt(cap[i], 2), int(ver_rec["y"][i] > 0.5),
            fmt(float(ver_rec["v"][i]), 3),
            fmt(float(cap[i] * ver_rec["y"][i] + ver_rec["v"][i]), 3),
            fmt(c["fixed"], 2),
        ])
    write_csv(
        OUT / "star3_expansion.csv",
        ["candidate", "capacity", "open_recovery", "expansion",
         "final_capacity", "fixed_cost"],
        expansion_rows,
    )

    # CSV: сводка.
    summary_rows = [
        ["min_unmet", int(res_min.status), fmt(float(res_min.fun), 3),
         fmt(ver_min["total_unmet"], 3), "0",
         "; ".join(candidates[i]["name"] for i in ver_min["opened"]),
         "", "", ""],
        ["min_cost_given_unmet", int(res_cost.status),
         fmt(float(res_cost.fun), 3), fmt(ver_cost["total_unmet"], 3), "0",
         "; ".join(candidates[i]["name"] for i in ver_cost["opened"]),
         fmt(float(fixed @ ver_cost["y"]), 3),
         fmt(float(np.sum(costs * ver_cost["x"])), 3), "0"],
        ["recovery", int(res_rec.status), fmt(float(res_rec.fun), 3),
         fmt(ver_rec["total_unmet"], 3), fmt(ver_rec["total_expansion"], 3),
         "; ".join(candidates[i]["name"] for i in ver_rec["opened"]),
         fmt(float(fixed @ ver_rec["y"]), 3),
         fmt(float(np.sum(costs * ver_rec["x"])), 3),
         fmt(float(EXPANSION_COST * ver_rec["v"].sum()), 3)],
    ]
    write_csv(
        OUT / "star3_summary.csv",
        ["mode", "status", "objective", "total_unmet", "total_expansion",
         "opened", "fixed_cost", "transport_cost", "expansion_cost"],
        summary_rows,
    )

    # CSV: проверка.
    write_csv(
        OUT / "star3_verification.csv",
        ["mode", "check", "value", "limit", "status"],
        [
            ["min_unmet", "demand_violation",
             fmt(ver_min["demand_violation"], 12), "1e-6",
             "OK" if ver_min["demand_violation"] <= 1e-6 else "FAIL"],
            ["min_unmet", "capacity_violation",
             fmt(ver_min["capacity_violation"], 12), "1e-6",
             "OK" if ver_min["capacity_violation"] <= 1e-6 else "FAIL"],
            ["min_unmet", "binary_violation",
             fmt(ver_min["binary_violation"], 12), "1e-6",
             "OK" if ver_min["binary_violation"] <= 1e-6 else "FAIL"],
            ["min_cost_given_unmet", "demand_violation",
             fmt(ver_cost["demand_violation"], 12), "1e-6",
             "OK" if ver_cost["demand_violation"] <= 1e-6 else "FAIL"],
            ["min_cost_given_unmet", "capacity_violation",
             fmt(ver_cost["capacity_violation"], 12), "1e-6",
             "OK" if ver_cost["capacity_violation"] <= 1e-6 else "FAIL"],
            ["recovery", "demand_violation",
             fmt(ver_rec["demand_violation"], 12), "1e-6",
             "OK" if ver_rec["demand_violation"] <= 1e-6 else "FAIL"],
            ["recovery", "capacity_violation",
             fmt(ver_rec["capacity_violation"], 12), "1e-6",
             "OK" if ver_rec["capacity_violation"] <= 1e-6 else "FAIL"],
            ["recovery", "expansion_violation",
             fmt(ver_rec["expansion_violation"], 12), "1e-6",
             "OK" if ver_rec["expansion_violation"] <= 1e-6 else "FAIL"],
            ["recovery", "binary_violation",
             fmt(ver_rec["binary_violation"], 12), "1e-6",
             "OK" if ver_rec["binary_violation"] <= 1e-6 else "FAIL"],
            ["recovery", "unmet_after_recovery",
             fmt(ver_rec["total_unmet"], 12), "1e-6",
             "OK" if ver_rec["total_unmet"] <= 1e-6 else "FAIL"],
        ],
    )

    with open(OUT / "star3_solver.log", "w", encoding="utf-8") as f:
        f.write("Задание со звёздочкой №3: эластичный фильтр\n")
        f.write(f"Стресс: спрос x{STRESS_FACTOR}, недоступен C1\n\n")
        f.write("=" * 78 + "\nШаг 1: min_unmet\n" + "=" * 78 + "\n")
        f.write(log_min + "\n")
        f.write("=" * 78 + "\nШаг 2: min_cost_given_unmet\n" + "=" * 78 + "\n")
        f.write(log_cost + "\n")
        f.write("=" * 78 + "\nШаг 3: recovery\n" + "=" * 78 + "\n")
        f.write(log_rec + "\n")

    plot_results(candidates, clients, demand_stress, ver_cost, ver_rec,
                 OUT / "star3_elastic.png")

    print("star3: готово")
    print(f"  min_unmet = {ver_min['total_unmet']:.2f}")
    print(f"  min_cost  = {ver_cost['objective']:.2f}, "
          f"unmet={ver_cost['total_unmet']:.2f}")
    print(f"  recovery  = {ver_rec['objective']:.2f}, "
          f"expansion={ver_rec['total_expansion']:.2f}, "
          f"unmet={ver_rec['total_unmet']:.2f}")
    print(f"  opened    = {[candidates[i]['name'] for i in ver_rec['opened']]}")


if __name__ == "__main__":
    main()
