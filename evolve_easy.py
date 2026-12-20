#!/usr/bin/env python3
"""Evolve easy-to-compute ellipse-perimeter correction formulas f(h).

Two mechanisms requested:
1. During training: restrict all constants to clean fractions (round(v * q) / q,
   default q=4 -> integers, halves, quarters) and penalize expensive ops
   (sqrt / division). Once accuracy meets the error threshold, minimize op cost.
2. Post-training rationalization: convert numeric constants in candidate trees
   with fractions.Fraction(v).limit_denominator(max_den) and re-evaluate exact
   holdout error.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import math
from pathlib import Path
import time
from typing import Iterator

import numpy as np

import evolve_ellipse as ee


OP_COST = {
    "h": 0.0,
    "c": 0.0,
    "+": 1.0,
    "-": 1.0,
    "*": 1.5,
    "/": 4.0,
    "sqrt": 8.0,
}

CONST_GRID = 4  # default: 1/4 steps (integers, .5, .25, .75)
TARGET_REL = 0.005  # 0.5% max relative error threshold (much better than 1+h/4's 1.825%)
MAX_NODES = 13
MAX_DEPTH = 6


def op_cost(n: ee.Node) -> float:
    if n.op in ("h", "c"):
        return 0.0
    if n.op == "sqrt":
        return OP_COST["sqrt"] + op_cost(n.left)
    return OP_COST[n.op] + op_cost(n.left) + op_cost(n.right)


def snap_value(v: float, grid: int = CONST_GRID) -> float:
    return round(float(v) * grid) / grid


def snap_tree(n: ee.Node, grid: int = CONST_GRID) -> ee.Node:
    if n.op == "c":
        return ee.constant(snap_value(n.value, grid))
    if n.op == "h":
        return ee.H
    if n.op == "sqrt":
        return ee.make_op("sqrt", snap_tree(n.left, grid))
    return ee.make_op(n.op, snap_tree(n.left, grid), snap_tree(n.right, grid))


def rationalize_tree(n: ee.Node, max_den: int = 16) -> ee.Node:
    if n.op == "c":
        f = Fraction(float(n.value)).limit_denominator(max_den)
        return ee.constant(float(f))
    if n.op == "h":
        return ee.H
    if n.op == "sqrt":
        return ee.make_op("sqrt", rationalize_tree(n.left, max_den))
    return ee.make_op(n.op, rationalize_tree(n.left, max_den), rationalize_tree(n.right, max_den))


def pretty_rational(n: ee.Node, max_den: int = 16) -> str:
    """Format a tree with exact Fraction literals (e.g. 5/4 instead of 1.25)."""
    prec = {"+": 1, "-": 1, "*": 2, "/": 2, "sqrt": 3}

    def fmt_c(v: float) -> str:
        f = Fraction(float(v)).limit_denominator(max_den)
        if f.denominator == 1:
            return str(f.numerator)
        return f"{f.numerator}/{f.denominator}"

    def go(cur: ee.Node, parent_prec: int, side: str, parent_op: str) -> str:
        if cur.op == "h":
            return "h"
        if cur.op == "c":
            return fmt_c(cur.value)
        if cur.op == "sqrt":
            p = 3
            text = f"sqrt({go(cur.left, 0, 'L', '')})"
        else:
            p = prec[cur.op]
            ls = go(cur.left, p, "L", cur.op)
            rs = go(cur.right, p, "R", cur.op)
            text = f"{ls} {cur.op} {rs}"
        need = p < parent_prec
        if p == parent_prec:
            if side == "R" and parent_op in ("-", "/"):
                need = True
            elif side == "R" and parent_op == "*" and cur.op == "/":
                need = True
        elif cur.op == "c" and Fraction(float(cur.value)).limit_denominator(max_den).denominator != 1:
            if parent_op in ("*", "/"):
                need = True
        return f"({text})" if need else text

    return go(n, 0, "L", "")


def easy_rand_const(rng: np.random.Generator, grid: int = CONST_GRID) -> ee.Node:
    small_ints = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12]
    r = rng.random()
    if r < 0.55:
        v = float(rng.choice(small_ints))
    elif r < 0.85:
        v = snap_value(float(rng.uniform(0.25, 6.0)), grid)
    else:
        v = snap_value(float(rng.uniform(-4.0, 12.0)), grid)
    return ee.constant(v)


def easy_random_tree(rng: np.random.Generator, depth: int, grid: int = CONST_GRID) -> ee.Node:
    if depth <= 0 or rng.random() < 0.35:
        return ee.H if rng.random() < 0.52 else easy_rand_const(rng, grid)
    if rng.random() < 0.08:
        return ee.make_op("sqrt", easy_random_tree(rng, depth - 1, grid))
    op = str(rng.choice(["+", "-", "*", "/"], p=[0.30, 0.25, 0.25, 0.20]))
    return ee.make_op(op, easy_random_tree(rng, depth - 1, grid), easy_random_tree(rng, depth - 1, grid))


def assess_easy(node: ee.Node, d: ee.Data, target_rel: float) -> ee.Individual:
    rel = ee.relative_errors(node, d)
    mr = float(np.max(rel))
    wr = float(np.sqrt(np.sum(d.w * rel * rel)))
    cost = op_cost(node) + 0.25 * ee.node_size(node)
    if mr <= target_rel:
        # Once under the threshold, minimize compute cost (tiny tie-breaker on error).
        fit = cost + mr
    else:
        # Above threshold: close the accuracy gap first, still lightly penalizing bloat.
        fit = 100.0 + 10.0 * mr + 0.02 * cost + 0.01 * wr
    return ee.Individual(node=node, max_rel=mr, wrms=wr, fitness=fit)


def tune_and_snap(node: ee.Node, d: ee.Data, grid: int, target_rel: float) -> ee.Node:
    """Run continuous least_squares, then snap constants to the grid and keep if better."""
    tuned = ee.tune_constants(node, d, max_nfev=35)
    snapped = snap_tree(tuned, grid)
    if ee.node_size(snapped) > MAX_NODES or ee.node_depth(snapped) > MAX_DEPTH:
        return node
    if assess_easy(snapped, d, target_rel).fitness < assess_easy(node, d, target_rel).fitness:
        return snapped
    return node


def mutate_easy(a: ee.Node, b: ee.Node, rng: np.random.Generator, grid: int) -> ee.Node | None:
    r = float(rng.random())
    if r < 0.42:
        child = ee.crossover(a, b, rng)
    elif r < 0.62:
        repl = easy_random_tree(rng, int(rng.integers(0, 3)), grid)
        child = ee.replace_at(a, int(rng.integers(ee.node_size(a))), repl)
    elif r < 0.78:
        cidx = ee.list_const_indices(a)
        if not cidx:
            return a
        idx = int(rng.choice(cidx))
        old = ee.subtree_at(a, idx).value
        step = 1.0 / grid
        delta = float(rng.choice([-4, -2, -1, 1, 2, 4])) * step
        v = max(-16.0, min(16.0, snap_value(old + delta, grid)))
        child = ee.replace_at(a, idx, ee.constant(v))
    elif r < 0.90:
        child = ee.op_mutation(a, rng)
    else:
        child = ee.hoist_mutation(a, rng)
    child = ee.simplify_tree(child)
    if ee.node_size(child) > MAX_NODES or ee.node_depth(child) > MAX_DEPTH:
        return None
    return snap_tree(child, grid)


def parse_expr_rational_demo(hv: np.ndarray, yv: np.ndarray, data: ee.Data) -> None:
    """Apply post-training Fraction(v).limit_denominator(16) to previously evolved formulas."""
    # From the prior high-precision run of evolve_ellipse.py
    def build_prev_1() -> ee.Node:
        return ee.make_op(
            "+",
            ee.constant(0.999959132),
            ee.make_op(
                "/",
                ee.H,
                ee.make_op(
                    "+",
                    ee.constant(4.47881718),
                    ee.make_op("/", ee.constant(1.26230657), ee.make_op("-", ee.H, ee.constant(2.54067846))),
                ),
            ),
        )

    def build_prev_2() -> ee.Node:
        return ee.make_op(
            "+",
            ee.constant(0.999991683),
            ee.make_op(
                "/",
                ee.H,
                ee.make_op(
                    "+",
                    ee.constant(4.20413574),
                    ee.make_op("/", ee.constant(0.27324999), ee.make_op("-", ee.make_op("sqrt", ee.H), ee.constant(1.50208673))),
                ),
            ),
        )

    print("\n--- 方案 B：对上次高精度进化公式做训练后有理化 ---")
    print("| 原公式 / 分母上限 | 有理化公式 f(h) | 算子代价 | 节点数 | 留出 max_rel | 留出 RMSE |")
    print("|---|---|---:|---:|---:|---:|")
    for name, node in [("Prev Top1 (raw)", build_prev_1()), ("Prev Top2 (raw)", build_prev_2())]:
        vmax, vrmse = ee.holdout_metrics(node, hv, yv)
        print(f"| {name} | {ee.pretty(node)} | {op_cost(node):.1f} | {ee.node_size(node)} | {vmax:.3e} | {vrmse:.3e} |")
        for max_den in (4, 8, 16):
            rn = rationalize_tree(node, max_den=max_den)
            rmax, rrmse = ee.holdout_metrics(rn, hv, yv)
            print(f"| {name.split(' ')[1]} limit_den={max_den} | {pretty_rational(rn, max_den)} | {op_cost(rn):.1f} | {ee.node_size(rn)} | {rmax:.3e} | {rrmse:.3e} |")


def try_plot(path: Path, candidates: list[tuple[str, ee.Node]]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    h = np.unique(np.concatenate((np.linspace(0.0, 0.95, 600), 1.0 - np.geomspace(0.05, 1.0e-4, 1100))))
    y = ee.true_factor(h)
    fig, ax = plt.subplots(figsize=(10.2, 5.8), constrained_layout=True)
    for label, node in candidates:
        rel = np.abs(ee.evaluate(node, h) / y - 1.0)
        ax.semilogy(h, np.maximum(rel, 1.0e-12), label=f"{label}: max {float(np.max(rel)):.2e}", linewidth=1.8)
    ax.axhline(TARGET_REL, color="#555", linestyle=":", linewidth=1.0, label=f"threshold {TARGET_REL:.1%}")
    ax.set_xlim(0.0, 0.9999)
    ax.set_xlabel("h = ((a - b) / (a + b))²")
    ax.set_ylabel("absolute relative error of f(h)")
    ax.set_title("Easy-to-compute ellipse perimeter approximations (clean constants)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] 已保存 {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="进化常数规整、计算廉价的椭圆周长近似公式")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--grid", type=int, default=CONST_GRID, help="常数网格分母（4=整数/0.5/0.25，2=整数/0.5，1=仅整数）")
    parser.add_argument("--target", type=float, default=TARGET_REL, help="达标误差门槛（默认 0.005 = 0.5%%）")
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--pop", type=int, default=260)
    args = parser.parse_args()

    t0 = time.perf_counter()
    deadline = t0 + args.seconds
    rng = np.random.default_rng(args.seed)
    data, hv = ee.make_data()
    yv = ee.true_factor(hv)

    cache: dict[ee.Node, ee.Individual] = {}
    tuned_seen: set[ee.Node] = set()

    def get_ind(n: ee.Node) -> ee.Individual:
        hit = cache.get(n)
        if hit is None:
            hit = assess_easy(n, data, args.target)
            cache[n] = hit
        return hit

    # Initial population (only clean constants on grid)
    seeds = [
        ee.make_op("+", ee.constant(1.0), ee.make_op("/", ee.H, ee.constant(4.0))),
        ee.make_op("+", ee.constant(1.0), ee.make_op("*", ee.constant(0.25), ee.H)),
        ee.make_op("+", ee.constant(1.0), ee.make_op("/", ee.H, ee.make_op("-", ee.constant(4.0), ee.H))),
    ]
    pop_nodes = list(seeds)
    seen = set(pop_nodes)
    while len(pop_nodes) < args.pop:
        n = easy_random_tree(rng, int(rng.integers(1, 5)), args.grid)
        if ee.node_size(n) <= MAX_NODES and ee.node_depth(n) <= MAX_DEPTH and n not in seen:
            pop_nodes.append(n)
            seen.add(n)
    pop = [get_ind(n) for n in pop_nodes]

    gen = 0
    while time.perf_counter() < deadline:
        gen += 1
        children: list[ee.Node] = []
        cseen: set[ee.Node] = set()
        tries = 0
        while len(children) < args.pop and tries < args.pop * 6:
            tries += 1
            p1 = ee.tournament(pop, rng, k=4)
            p2 = ee.tournament(pop, rng, k=4)
            ch = mutate_easy(p1.node, p2.node, rng, args.grid)
            if ch is not None and ch not in cseen:
                children.append(ch)
                cseen.add(ch)
        cinds = [get_ind(n) for n in children]

        # Occasional least_squares -> snap to grid on top promising untuned candidates
        refined: list[ee.Individual] = []
        cands = sorted(cinds, key=lambda x: (x.fitness, x.max_rel))
        done = 0
        for ind in cands:
            if done >= 3:
                break
            if ind.node in tuned_seen:
                continue
            tuned_seen.add(ind.node)
            done += 1
            sn = tune_and_snap(ind.node, data, args.grid, args.target)
            if sn != ind.node:
                refined.append(get_ind(sn))

        pool = {x.node: x for x in (pop + cinds + refined)}
        pop = sorted(pool.values(), key=lambda x: (x.fitness, x.max_rel, op_cost(x.node), ee.node_size(x.node)))[: args.pop]

        if gen == 1 or gen % 25 == 0:
            b = pop[0]
            print(
                f"[gen {gen:03d} | t={time.perf_counter() - t0:5.2f}s] "
                f"max_rel={b.max_rel:.3e} cost={op_cost(b.node):4.1f} nodes={ee.node_size(b.node):2d} "
                f"expr={pretty_rational(b.node, args.grid)}",
                flush=True,
            )

    # Pick best clean formula per accuracy tier from cache
    tiers = [
        ("<= 1.0%", 0.01),
        ("<= 0.5%", 0.005),
        ("<= 0.2%", 0.002),
        ("<= 0.1%", 0.001),
        ("<= 0.05%", 0.0005),
    ]
    print(f"\n[done] gen={gen} unique={len(cache)} elapsed={time.perf_counter() - t0:.2f}s grid=1/{args.grid} target={args.target:.3%}")
    print("\n--- 方案 A：训练时锁定常数网格（1/4 步长：整数 / 半整数 / 四分之一整数）分档最优 ---")
    print("| 精度档 | 公式 f(h) | 算子代价 | 节点数 | 留出 max_rel | 留出 RMSE |")
    print("|---|---|---:|---:|---:|---:|")
    plot_items: list[tuple[str, ee.Node]] = []
    seen_plot: set[ee.Node] = set()
    for label, thr in tiers:
        ok = [x for x in cache.values() if x.max_rel <= thr]
        if not ok:
            continue
        best = min(ok, key=lambda x: (op_cost(x.node), ee.node_size(x.node), x.max_rel))
        vmax, vrmse = ee.holdout_metrics(best.node, hv, yv)
        print(f"| {label} | {pretty_rational(best.node, args.grid)} | {op_cost(best.node):.1f} | {ee.node_size(best.node)} | {vmax:.3e} | {vrmse:.3e} |")
        if best.node not in seen_plot:
            plot_items.append((f"Easy {label}", best.node))
            seen_plot.add(best.node)

    # Baselines
    print("\n--- 基线对照 ---")
    for name, node in ee.baseline_nodes():
        vmax, vrmse = ee.holdout_metrics(node, hv, yv)
        print(f"| {name} | {ee.pretty(node)} | {op_cost(node):.1f} | {ee.node_size(node)} | {vmax:.3e} | {vrmse:.3e} |")
        plot_items.append((name, node))

    parse_expr_rational_demo(hv, yv, data)
    try_plot(Path(__file__).resolve().parent / "error_easy.png", plot_items)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
