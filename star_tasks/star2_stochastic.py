# -*- coding: utf-8 -*-
"""Задание со звёздочкой №2 (п. 7 методички).

Двухэтапная стохастическая модель размещения складов с тремя сценариями
спроса. Первый этап — решение об открытии складов y_i. Второй этап —
перевозки x_ij^s и аварийная закупка u_j^s при реализации сценария s.

Сравнение:
    * stochastic — здесь-и-сейчас решение, учитывающее все сценарии;
    * EV         — детерминированное решение по среднему спросу;
    * PI         — решение с полной информацией (wait-and-see).

Метрики: VSS (value of stochastic solution) и EVPI (expected value of
perfect information).

Запуск:
    python star_tasks/star2_stochastic.py
"""

from __future__ import annotations

import sys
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


SCENARIOS = [
    {"name": "low", "factor": 0.75, "prob": 0.25},
    {"name": "base", "factor": 1.00, "prob": 0.50},
    {"name": "high", "factor": 1.30, "prob": 0.25},
]
PENALTY = 100.0  # тыс. руб. за единицу неудовлетворённого спроса


def build_stochastic_model(costs, fixed, cap, demand, scenarios,
                           penalty=PENALTY, strong=True):
    """Строит двухэтапную MILP: y — первый этап, x^s, u^s — второй."""
    n, m = costs.shape
    S = len(scenarios)
    n_x = n * m
    n_u = m
    n_y = n
    total = n_y + S * (n_x + n_u)

    def y_index(i):
        return i

    def x_offset(s):
        return n_y + s * (n_x + n_u)

    def u_offset(s):
        return n_y + s * (n_x + n_u) + n_x

    c_obj = np.zeros(total)
    c_obj[:n_y] = fixed
    for s, sc in enumerate(scenarios):
        c_obj[x_offset(s):x_offset(s) + n_x] = sc["prob"] * costs.flatten()
        c_obj[u_offset(s):u_offset(s) + n_u] = sc["prob"] * penalty

    A_ub, b_ub = [], []
    # Мощность: sum_j x_ij^s <= cap_i y_i.
    for s in range(S):
        for i in range(n):
            row = np.zeros(total)
            row[x_offset(s) + i * m:x_offset(s) + (i + 1) * m] = 1.0
            row[y_index(i)] = -cap[i]
            A_ub.append(row)
            b_ub.append(0.0)

    if strong:
        # Усиление: x_ij^s <= d_j^s y_i.
        for s, sc in enumerate(scenarios):
            d_s = demand * sc["factor"]
            for i in range(n):
                for j in range(m):
                    row = np.zeros(total)
                    row[x_offset(s) + i * m + j] = 1.0
                    row[y_index(i)] = -d_s[j]
                    A_ub.append(row)
                    b_ub.append(0.0)

    A_eq, b_eq = [], []
    # Спрос: sum_i x_ij^s + u_j^s = d_j^s.
    for s, sc in enumerate(scenarios):
        d_s = demand * sc["factor"]
        for j in range(m):
            row = np.zeros(total)
            row[x_offset(s) + j:x_offset(s) + n_x:m] = 1.0
            row[u_offset(s) + j] = 1.0
            A_eq.append(row)
            b_eq.append(d_s[j])

    integrality = np.zeros(total)
    integrality[:n_y] = 1.0
    lb = np.zeros(total)
    ub = np.full(total, np.inf)
    ub[:n_y] = 1.0
    return (np.array(A_ub), np.array(b_ub), np.array(A_eq), np.array(b_eq),
            c_obj, integrality, lb, ub, n_y, n_x, n_u, S)


def extract_stochastic(res, n, m, S):
    y = res.x[:n]
    xs, us = [], []
    for s in range(S):
        off = n + s * (n * m + m)
        xs.append(res.x[off:off + n * m].reshape(n, m))
        us.append(res.x[off + n * m:off + n * m + m])
    return y, xs, us


def verify_stochastic(res, costs, fixed, cap, demand, scenarios, n, m, S,
                      penalty=PENALTY, tol=1e-6):
    y, xs, us = extract_stochastic(res, n, m, S)
    checks = []
    for s, sc in enumerate(scenarios):
        d_s = demand * sc["factor"]
        delivered = xs[s].sum(axis=0) + us[s]
        checks.append(float(np.max(np.abs(delivered - d_s))))
        used = xs[s].sum(axis=1)
        checks.append(float(np.max(np.maximum(0.0, used - cap * y))))
    binary_violation = float(np.max(np.minimum(np.abs(y), np.abs(1.0 - y))))
    obj = float(fixed @ y)
    for s, sc in enumerate(scenarios):
        obj += sc["prob"] * (float(np.sum(costs * xs[s]))
                             + penalty * float(us[s].sum()))
    return {
        "y": y, "xs": xs, "us": us,
        "max_constraint_violation": max(checks) if checks else 0.0,
        "max_binary_violation": binary_violation,
        "objective": obj,
        "opened": [i for i in range(n) if y[i] > 0.5],
    }


def evaluate_fixed_open(opened, costs, fixed, cap, demand_s, penalty=PENALTY):
    """Оценивает фиксированный набор складов на одном сценарии."""
    n, m = costs.shape
    n_x = n * m
    total = n_x + m
    c_obj = np.concatenate([costs.flatten(), np.full(m, penalty)])

    A_ub, b_ub = [], []
    for i in range(n):
        row = np.zeros(total)
        row[i * m:(i + 1) * m] = 1.0
        A_ub.append(row)
        b_ub.append(cap[i] if i in opened else 0.0)
    A_ub = np.array(A_ub)
    b_ub = np.array(b_ub)

    A_eq, b_eq = [], []
    for j in range(m):
        row = np.zeros(total)
        row[j:n_x:m] = 1.0
        row[n_x + j] = 1.0
        A_eq.append(row)
        b_eq.append(demand_s[j])
    A_eq = np.array(A_eq)
    b_eq = np.array(b_eq)

    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, None)] * total, method="highs")
    if not res.success:
        return None
    x = res.x[:n_x].reshape(n, m)
    u = res.x[n_x:]
    transport = float(np.sum(costs * x))
    unmet = float(u.sum())
    return {
        "transport": transport,
        "unmet": unmet,
        "total": float(fixed[list(opened)].sum()) + transport + penalty * unmet,
        "x": x, "u": u,
    }


def deterministic_ev(costs, fixed, cap, demand, scenarios, penalty=PENALTY):
    expected_demand = sum(sc["prob"] * sc["factor"] for sc in scenarios) * demand
    res, log = lab.solve_milp_model(costs, fixed, cap, expected_demand,
                                    strong=True, disp=True)
    if not res.success:
        raise RuntimeError(f"EV-задача не решена: {res.message}")
    ver = lab.verify_milp(res, costs, fixed, cap, expected_demand)
    opened = ver["opened"]
    rows = []
    expected_cost = 0.0
    for sc in scenarios:
        d_s = demand * sc["factor"]
        ev = evaluate_fixed_open(opened, costs, fixed, cap, d_s, penalty)
        if ev is None:
            raise RuntimeError(f"EV-решение недопустимо в сценарии {sc['name']}")
        expected_cost += sc["prob"] * ev["total"]
        rows.append({"scenario": sc["name"], "prob": sc["prob"],
                     "factor": sc["factor"], "cost": ev["total"],
                     "unmet": ev["unmet"], "transport": ev["transport"],
                     "opened": opened})
    return {
        "opened": opened,
        "expected_cost": expected_cost,
        "expected_demand": expected_demand,
        "scenarios": rows,
        "milp": res,
        "log": log,
    }


def perfect_information(costs, fixed, cap, demand, scenarios):
    rows = []
    expected_cost = 0.0
    for sc in scenarios:
        d_s = demand * sc["factor"]
        res, _ = lab.solve_milp_model(costs, fixed, cap, d_s, strong=True)
        if not res.success:
            raise RuntimeError(f"PI-задача не решена: {sc['name']}")
        ver = lab.verify_milp(res, costs, fixed, cap, d_s)
        expected_cost += sc["prob"] * float(res.fun)
        rows.append({"scenario": sc["name"], "prob": sc["prob"],
                     "factor": sc["factor"], "cost": float(res.fun),
                     "opened": ver["opened"]})
    return {"expected_cost": expected_cost, "scenarios": rows}


def plot_results(ev, stochastic, pi, path):
    labels = [sc["name"] for sc in SCENARIOS]
    x = np.arange(len(labels))
    width = 0.26

    ev_costs = [r["cost"] for r in ev["scenarios"]]
    # Пересчитываем стоимость стохастического решения по сценариям.
    fixed_cost = float(stochastic["fixed_cost"])
    st_costs = []
    for s, sc in enumerate(SCENARIOS):
        transport = float(np.sum(stochastic["costs"] * stochastic["xs"][s]))
        unmet = float(stochastic["us"][s].sum())
        st_costs.append(fixed_cost + transport + PENALTY * unmet)
    pi_costs = [r["cost"] for r in pi["scenarios"]]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - width, ev_costs, width, label="EV (средний спрос)",
           color="#95A5A6")
    ax.bar(x, st_costs, width, label="Stochastic", color="#2F5D8A")
    ax.bar(x + width, pi_costs, width, label="Perfect information",
           color="#27AE60")
    for i, vals in enumerate(zip(ev_costs, st_costs, pi_costs)):
        for j, v in enumerate(vals):
            ax.text(i + (j - 1) * width, v + 30, f"{v:.0f}",
                    ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{sc['name']}\n({sc['factor']:.2f}·d, p={sc['prob']:.2f})"
                        for sc in SCENARIOS])
    ax.set_ylabel("Затраты, тыс. руб.")
    ax.set_title("Стоимость решения по сценариям: EV vs stochastic vs PI")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def main():
    candidates, clients, costs, params, fixed, cap, demand = load_lab3()
    n, m = costs.shape
    S = len(SCENARIOS)

    # Стохастическая MILP.
    (A_ub, b_ub, A_eq, b_eq, c_obj, integrality, lb, ub,
     n_y, n_x, n_u, n_s) = build_stochastic_model(
        costs, fixed, cap, demand, SCENARIOS)
    res, log = solve_milp_capture(c_obj, A_ub, b_ub, A_eq, b_eq,
                                  integrality, lb, ub, disp=True)
    if not res.success:
        raise RuntimeError(f"Стохастическая задача не решена: {res.message}")
    ver = verify_stochastic(res, costs, fixed, cap, demand, SCENARIOS,
                            n, m, S)
    metrics = solver_metrics(res, log)

    stochastic = {
        "y": ver["y"], "xs": ver["xs"], "us": ver["us"],
        "costs": costs, "fixed_cost": float(fixed @ ver["y"]),
        "opened": ver["opened"], "objective": float(res.fun),
        "expected_cost": ver["objective"],
        "metrics": metrics,
    }

    ev = deterministic_ev(costs, fixed, cap, demand, SCENARIOS)
    pi = perfect_information(costs, fixed, cap, demand, SCENARIOS)
    vss = ev["expected_cost"] - stochastic["expected_cost"]
    # EVPI = стоимость stochastic-решения минус стоимость решения с полной
    # информацией; PI не может быть дороже stochastic.
    evpi = stochastic["expected_cost"] - pi["expected_cost"]

    # Построчные результаты по сценариям.
    scenario_rows = []
    for s, sc in enumerate(SCENARIOS):
        transport = float(np.sum(costs * stochastic["xs"][s]))
        unmet = float(stochastic["us"][s].sum())
        st_cost = stochastic["fixed_cost"] + transport + PENALTY * unmet
        ev_row = ev["scenarios"][s]
        pi_row = pi["scenarios"][s]
        scenario_rows.append([
            sc["name"], fmt(sc["prob"], 2), fmt(sc["factor"], 2),
            fmt(sc["factor"] * demand.sum(), 1),
            fmt(ev_row["cost"], 2), fmt(ev_row["unmet"], 2),
            fmt(st_cost, 2), fmt(unmet, 2),
            fmt(pi_row["cost"], 2),
            "; ".join(candidates[i]["name"] for i in ev_row["opened"]),
            "; ".join(candidates[i]["name"] for i in stochastic["opened"]),
            "; ".join(candidates[i]["name"] for i in pi_row["opened"]),
        ])

    write_csv(
        OUT / "star2_scenarios.csv",
        ["scenario", "probability", "demand_factor", "total_demand",
         "ev_cost", "ev_unmet", "stochastic_cost", "stochastic_unmet",
         "perfect_info_cost", "ev_opened", "stochastic_opened",
         "perfect_info_opened"],
        scenario_rows,
    )

    write_csv(
        OUT / "star2_summary.csv",
        ["metric", "value"],
        [
            ["stochastic_objective", fmt(stochastic["objective"], 2)],
            ["ev_expected_cost", fmt(ev["expected_cost"], 2)],
            ["perfect_info_expected_cost", fmt(pi["expected_cost"], 2)],
            ["VSS", fmt(vss, 2)],
            ["EVPI", fmt(evpi, 2)],
            ["stochastic_opened", "; ".join(candidates[i]["name"]
                                            for i in stochastic["opened"])],
            ["ev_opened", "; ".join(candidates[i]["name"] for i in ev["opened"])],
            ["penalty_per_unit", fmt(PENALTY, 2)],
            ["nodes", metrics["nodes"]],
            ["lp_iterations", metrics["lp_iterations"]],
        ],
    )

    # Потоки по сценариям.
    flow_rows = []
    for s, sc in enumerate(SCENARIOS):
        for i, c in enumerate(candidates):
            for j, cl in enumerate(clients):
                flow_rows.append([sc["name"], c["name"], cl["name"],
                                  fmt(float(stochastic["xs"][s][i, j]), 3)])
    write_csv(OUT / "star2_flows.csv",
              ["scenario", "candidate", "client", "flow"], flow_rows)

    # Независимая проверка.
    write_csv(
        OUT / "star2_verification.csv",
        ["check", "value", "limit", "status"],
        [
            ["max_constraint_violation",
             fmt(ver["max_constraint_violation"], 12), "1e-6",
             "OK" if ver["max_constraint_violation"] <= 1e-6 else "FAIL"],
            ["max_binary_violation",
             fmt(ver["max_binary_violation"], 12), "1e-6",
             "OK" if ver["max_binary_violation"] <= 1e-6 else "FAIL"],
            ["objective_recomputed_vs_solver",
             fmt(abs(ver["objective"] - float(res.fun)), 12), "1e-6",
             "OK" if abs(ver["objective"] - float(res.fun)) <= 1e-6 else "FAIL"],
        ],
    )

    with open(OUT / "star2_solver.log", "w", encoding="utf-8") as f:
        f.write("Задание со звёздочкой №2: двухэтапная стохастическая MILP\n")
        f.write(f"Сценарии: {SCENARIOS}\nШтраф: {PENALTY}\n\n")
        f.write(log)

    plot_results(ev, stochastic, pi, OUT / "star2_stochastic.png")

    print("star2: готово")
    print(f"  stochastic = {stochastic['objective']:.2f}")
    print(f"  EV         = {ev['expected_cost']:.2f}")
    print(f"  PI         = {pi['expected_cost']:.2f}")
    print(f"  VSS        = {vss:.2f}")
    print(f"  EVPI       = {evpi:.2f}")
    print(f"  opened     = {[candidates[i]['name'] for i in stochastic['opened']]}")


if __name__ == "__main__":
    main()
