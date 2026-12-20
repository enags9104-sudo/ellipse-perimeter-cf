#!/usr/bin/env python3
"""Focused search for ultra-compact, small-integer ellipse perimeter factor f(h).

Every candidate enforces f(0) = 1 structurally (exact for circles) and uses
only small integers with at most 0 or 1 sqrt.  Evaluated on the exact same
h in [0, 0.9999] holdout grid as evolve_ellipse.py.
"""

from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np

import evolve_ellipse as ee


def eval_rel(pred: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if not np.all(np.isfinite(pred)):
        return float("inf"), float("inf")
    rel = np.abs(pred / y - 1.0)
    return float(np.max(rel)), float(np.sqrt(np.mean(rel * rel)))


def main() -> int:
    t0 = time.perf_counter()
    _, hv = ee.make_data()
    yv = ee.true_factor(hv)
    # Use a fast subset for screening, then verify winners on full 4298-point holdout.
    idx = np.linspace(0, len(hv) - 1, 220, dtype=int)
    hs = hv[idx]
    ys = yv[idx]

    # Track best per (family, nodes)
    candidates: list[tuple[float, float, int, int, str, str, callable]] = []

    def consider(family: str, expr: str, nodes: int, op_cost: float, fn) -> None:
        with np.errstate(all="ignore"):
            ps = fn(hs)
        mr, _ = eval_rel(ps, ys)
        if mr < 1.5e-3:
            with np.errstate(all="ignore"):
                pf = fn(hv)
            fmr, frmse = eval_rel(pf, yv)
            candidates.append((fmr, frmse, nodes, op_cost, family, expr, fn))

    # Family 1: 1 + h * (a - b*h) / (c - d*h)   [zero sqrt, 1 div!]
    # Also note when a=4, b=1, c=16, d=5 we get our previous winner 1 + h(4-h)/(16-5h)
    # (11 nodes in CF form 1 + h/(5 - 4/(4-h))).
    # Search small integers with exact Maclaurin start: a/c ~ 1/4, so c = 4*a (or near).
    print("Searching Family 1: 1 + h*(a - b*h)/(c - d*h) ...")
    best_f1 = (1.0, None)
    for a in range(1, 26):
        c = 4 * a
        for dc in (-1, 0, 1):
            cc = c + dc
            if cc <= 0:
                continue
            for b in range(0, a + 1):
                for d in range(1, cc):
                    if cc - d <= 0:
                        continue
                    # Endpoint check at h=1: 1 + (a-b)/(cc-d) should be near 4/pi ~ 1.27324
                    val1 = 1.0 + (a - b) / (cc - d)
                    if abs(val1 - 4.0 / math.pi) > 0.0025:
                        continue
                    g = math.gcd(math.gcd(a, b), math.gcd(cc, d))
                    if g > 1:
                        continue
                    fn = lambda h, a=a, b=b, c=cc, d=d: 1.0 + h * (a - b * h) / (c - d * h)
                    expr = f"1 + h*({a}-{b}*h)/({cc}-{d}*h)" if b else f"1 + {a}*h/({cc}-{d}*h)"
                    nodes = 11 if b else 9
                    cost = 8.5 if b else 7.5
                    consider("F1-rat(1,1)", expr, nodes, cost, fn)
                    # Check if simple continued fraction 1 + h / (p - q / (r - h))
                    if b == 1 and d == a + 1:
                        p = d
                        r = a
                        q = p * r - cc
                        if q > 0 and p > 0 and r > 0:
                            pass
                    if b == 0:
                        continue

    # Family 2: 1 + h / (p - h / (q - h))   [zero sqrt, ultra-compact 9 nodes]
    print("Searching Family 2: 1 + h / (p - h / (q - r*h)) ...")
    for p in np.arange(3.0, 5.01, 0.25):
        for q in np.arange(2.0, 6.01, 0.25):
            for r in np.arange(0.0, 3.01, 0.25):
                denom1 = q - r * 1.0
                if abs(denom1) < 1e-6:
                    continue
                denom0 = p - 1.0 / denom1
                if denom0 <= 0.1:
                    continue
                if abs(1.0 + 1.0 / denom0 - 4.0 / math.pi) > 0.003:
                    continue
                if p == int(p) and q == int(q) and r == int(r):
                    ip, iq, ir = int(p), int(q), int(r)
                    nodes = 9 if ir == 1 else (7 if ir == 0 else 11)
                    cost = 10.0 if ir == 1 else (9.0 if ir == 0 else 11.5)
                    fn = lambda h, p=ip, q=iq, r=ir: 1.0 + h / (p - h / (q - r * h))
                    expr = f"1 + h/({ip} - h/({iq} - {ir}*h))" if ir not in (0, 1) else (
                        f"1 + h/({ip} - h/({iq} - h))" if ir == 1 else f"1 + h/({ip} - h/{iq})"
                    )
                    consider("F2-CF-int", expr, nodes, cost, fn)

    # Family 3: Ramanujan-like SINGLE sqrt with small integers:
    # 1 + h / (a + sqrt(b - c*h))   [ONLY 9 nodes! 5 fewer than Ramanujan II!]
    print("Searching Family 3: 1 + h / (a + sqrt(b - c*h)) ...")
    for a in range(1, 10):
        for b in range(0, 17):
            for c in range(1, b + 1):
                if b - c < 0:
                    continue
                val1 = 1.0 + 1.0 / (a + math.sqrt(b - c))
                if abs(val1 - 4.0 / math.pi) > 0.003:
                    continue
                fn = lambda h, a=a, b=b, c=c: 1.0 + h / (a + np.sqrt(np.maximum(b - c * h, 0.0)))
                expr = f"1 + h/({a} + sqrt({b} - {c}*h))" if c != 1 else f"1 + h/({a} + sqrt({b} - h))"
                nodes = 10 if c != 1 else 8
                consider("F3-1sqrt-small", expr, nodes, 14.0 if c != 1 else 13.0, fn)

    # Family 4: 1 + a*h / (b + sqrt(c - d*h))   [Ramanujan II general integer family]
    print("Searching Family 4: 1 + a*h / (b + sqrt(c - d*h)) ...")
    for a in range(1, 10):
        for b in range(a, 10 * a):
            # Target near h=0: a / (b + sqrt(c)) ~ 1/4
            for c in range(1, 17):
                if abs(a / (b + math.sqrt(c)) - 0.25) > 0.02:
                    continue
                for d in range(1, c + 1):
                    val1 = 1.0 + a / (b + math.sqrt(c - d))
                    if abs(val1 - 4.0 / math.pi) > 0.0015:
                        continue
                    g = math.gcd(math.gcd(a, b), math.gcd(c, d))
                    if g > 1 and c not in (4, 9, 16):
                        continue
                    fn = lambda h, a=a, b=b, c=c, d=d: 1.0 + (a * h) / (b + np.sqrt(np.maximum(c - d * h, 0.0)))
                    expr = f"1 + {a}*h/({b} + sqrt({c} - {d}*h))" if a != 1 else f"1 + h/({b} + sqrt({c} - {d}*h))"
                    nodes = 12 if a != 1 else 10
                    consider("F4-Ram-int", expr, nodes, 15.5 if a != 1 else 14.0, fn)

    # Family 5: 1 + h / (a + b * sqrt(1 - c*h)) or 1 + h / (a - b * h / (c - d * h))
    # Special ultra-clean form with sqrt(1 - h): 1 + h / (a + sqrt(1 - h)) or (a - sqrt(1 - h))
    print("Searching Family 5: 1 + a*h / (b + c*sqrt(1 - h)) and 1 + h / (a + b*h + c*sqrt(1 - h)) ...")
    for a in range(1, 12):
        for b in range(1, 20):
            for c in range(1, 10):
                val1 = 1.0 + a / b
                if abs(val1 - 4.0 / math.pi) > 0.0015:
                    continue
                if abs(a / (b + c) - 0.25) > 0.03:
                    continue
                fn = lambda h, a=a, b=b, c=c: 1.0 + (a * h) / (b + c * np.sqrt(np.maximum(1.0 - h, 0.0)))
                expr = f"1 + {a}*h/({b} + {c}*sqrt(1 - h))" if a != 1 and c != 1 else (
                    f"1 + {a}*h/({b} + sqrt(1 - h))" if c == 1 and a != 1 else (
                        f"1 + h/({b} + {c}*sqrt(1 - h))" if a == 1 and c != 1 else f"1 + h/({b} + sqrt(1 - h))"
                    )
                )
                nodes = 12 - (2 if a == 1 else 0) - (2 if c == 1 else 0)
                consider("F5-sqrt(1-h)", expr, nodes, 13.0 + (1.5 if a != 1 else 0) + (1.5 if c != 1 else 0), fn)

    # Family 6: 1 + a*h / (b + sqrt(c + d*(1-h))) / simple Padé-sqrt
    # Family 7: 1 + h / (4 - h / (4 - h/a))  -> classic Gauss CF approximations!
    print("Searching Family 7: 1 + h/(4 - h/(4 - h/a)) and 1 + h*(a + b*h)/(c + d*h) ...")
    for a in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16):
        fn = lambda h, a=a: 1.0 + h / (4.0 - h / (4.0 - h / a))
        consider("F7-GaussCF", f"1 + h/(4 - h/(4 - h/{a}))", 11, 14.0, fn)

    # Family 8: (a + b*h) / (a - c*h) -> single division, zero sqrt, 7 nodes
    print("Searching Family 8: 1 + h/(a - b*h) or (a + b*h)/(c - d*h) with larger ints ...")
    for c in range(1, 80):
        # 1 + h * (c/4) / (c - d*h) -> try exact small ratios
        pass
    for p in range(1, 60):
        for q in range(1, 60):
            # 1 + p*h / (4*p - q*h)  [exact at h=0!]
            den1 = 4 * p - q
            if den1 <= 0:
                continue
            val1 = 1.0 + p / den1
            if abs(val1 - 4.0 / math.pi) > 0.002:
                continue
            if math.gcd(p, q) > 1:
                continue
            fn = lambda h, p=p, q=q: 1.0 + (p * h) / (4 * p - q * h)
            consider("F8-Pade(1,1)", f"1 + {p}*h/({4*p} - {q}*h)", 9, 7.5, fn)

    # Deduplicate by expr and compute exact max_rel / RMSE
    seen = set()
    uniq = []
    for row in candidates:
        if row[5] not in seen:
            seen.add(row[5])
            uniq.append(row)

    uniq.sort(key=lambda r: r[0])

    print(f"\nFound {len(uniq)} candidates with max_rel < 1.5e-3 in {time.perf_counter() - t0:.2f}s")

    print("\n=== Top 12 总体最高精度（小整数、无长小数）===")
    print("| 族 | 公式 f(h) | 节点数 | 算子代价 | 留出 max_rel | 留出 RMSE |")
    print("|---|---|---:|---:|---:|---:|")
    for mr, rmse, nodes, cost, fam, expr, _ in uniq[:12]:
        print(f"| {fam} | `{expr}` | {nodes} | {cost:.1f} | {mr:.3e} | {rmse:.3e} |")

    # Zero-sqrt champions with <= 11 nodes
    print("\n=== 零开方（无 sqrt）且节点数 <= 11 最优 Top 8 ===")
    print("| 族 | 公式 f(h) | 节点数 | 算子代价 | 留出 max_rel | 留出 RMSE |")
    print("|---|---|---:|---:|---:|---:|")
    no_sqrt = [r for r in uniq if "sqrt" not in r[5] and r[2] <= 11]
    for mr, rmse, nodes, cost, fam, expr, _ in no_sqrt[:8]:
        print(f"| {fam} | `{expr}` | {nodes} | {cost:.1f} | {mr:.3e} | {rmse:.3e} |")

    # Exact Pareto front on (nodes, max_rel)
    print("\n=== 节点数—精度 Pareto 前沿 ===")
    print("| 节点数 | 族 | 公式 f(h) | 算子代价 | 留出 max_rel | 留出 RMSE |")
    print("|---:|---|---|---:|---:|---:|")
    by_nodes: dict[int, tuple] = {}
    for r in uniq:
        n = r[2]
        if n not in by_nodes or r[0] < by_nodes[n][0]:
            by_nodes[n] = r
    best_so_far = float("inf")
    for n in sorted(by_nodes):
        r = by_nodes[n]
        if r[0] < best_so_far:
            best_so_far = r[0]
            print(f"| {n} | {r[4]} | `{r[5]}` | {r[3]:.1f} | {r[0]:.3e} | {r[1]:.3e} |")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
