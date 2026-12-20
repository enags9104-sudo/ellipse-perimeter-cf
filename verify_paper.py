#!/usr/bin/env python3
"""Generate exact numerical results and a publication-grade comparison figure
for the short paper on f*(h) = 1 + h / (4 - h / (4 - h)).
"""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_ellipse as ee


def pade_coeffs(m: int, n: int) -> tuple[list[Fraction], list[Fraction]]:
    c = [Fraction(1)]
    for k in range(1, m + n + 1):
        b = Fraction(1)
        for j in range(k):
            b *= Fraction(1, 2) - j
        b /= math.factorial(k)
        c.append(b * b)
    if n == 0:
        return c[: m + 1], [Fraction(1)]
    A = []
    for k in range(m + 1, m + n + 1):
        row = [c[k - j] if k - j >= 0 else Fraction(0) for j in range(1, n + 1)] + [-c[k]]
        A.append(row)
    for i in range(n):
        piv = i
        while A[piv][i] == 0:
            piv += 1
        A[i], A[piv] = A[piv], A[i]
        d = A[i][i]
        A[i] = [x / d for x in A[i]]
        for r in range(n):
            if r != i and A[r][i] != 0:
                f = A[r][i]
                A[r] = [A[r][j] - f * A[i][j] for j in range(n + 1)]
    q = [Fraction(1)] + [A[i][n] for i in range(n)]
    p = [sum(c[k - j] * q[j] for j in range(min(k, n) + 1)) for k in range(m + 1)]
    return p, q


def eval_pq(p: list[Fraction], q: list[Fraction], h: np.ndarray) -> np.ndarray:
    num = sum(float(a) * h**i for i, a in enumerate(p))
    den = sum(float(b) * h**i for i, b in enumerate(q))
    return num / den


def main() -> int:
    # Dense verification grid over [0, 1)
    h = np.unique(
        np.concatenate(
            [
                np.array([0.0]),
                np.geomspace(1e-8, 0.5, 1000),
                np.linspace(0.5, 0.9999, 2500),
                1.0 - np.geomspace(1e-4, 1e-10, 1200),
            ]
        )
    )
    y = ee.true_factor(h)

    f_star = 1.0 + h / (4.0 - h / (4.0 - h))
    f_ram = 1.0 + 3.0 * h / (10.0 + np.sqrt(4.0 - 3.0 * h))
    f_ram1 = 3.0 - np.sqrt(4.0 - h)
    f_hudson = 1.0 + h / 4.0
    p11, q11 = pade_coeffs(1, 1)
    p21, q21 = pade_coeffs(2, 1)
    p22, q22 = pade_coeffs(2, 2)
    p32, q32 = pade_coeffs(3, 2)

    e_star = (f_star - y) / y
    e_ram = (f_ram - y) / y
    limit_err = 1.0 - 7.0 * math.pi / 22.0

    print("=== Pointwise Signed Relative Error (f - f_true)/f_true ===")
    print(f"limit at h=1: -(1 - 7*pi/22) = {-limit_err:.9e}")
    print(f"f*   min: {float(np.min(e_star)):+.9e} at h={float(h[np.argmin(e_star)]):.8f}")
    print(f"f*   max: {float(np.max(e_star)):+.9e} at h={float(h[np.argmax(e_star)]):.8f}")
    print(f"Ram2 min: {float(np.min(e_ram)):+.9e} at h={float(h[np.argmin(e_ram)]):.8f}")
    print(f"Ram2 max: {float(np.max(e_ram)):+.9e} at h={float(h[np.argmax(e_ram)]):.8f}")
    print(f"|e_star| <= 1 - 7*pi/22 everywhere on [0, 1): {bool(np.all(np.abs(e_star) <= limit_err + 1e-12))}")
    print(f"f_star beats Ram2 at h >= h_cross; checking crossings of |e_star| - |e_ram|:")
    diff_abs = np.abs(e_star) - np.abs(e_ram)
    cross_idx = np.where(np.diff(np.sign(diff_abs)))[0]
    for i in cross_idx:
        print(f"  |e_star| == |e_ram| near h={float(h[i]):.6f}  (|e|={float(np.abs(e_star[i])):.3e})")
    zero_idx = np.where(np.diff(np.sign(e_star)))[0]
    for i in zero_idx:
        if h[i] > 1e-4:
            print(f"  f* == f_true zero crossing near h={float(h[i]):.6f}")

    # Uniform RMSE over [0, 1) (approximated with fine uniform grid)
    hu = np.linspace(0.0, 0.999999, 20001)
    yu = ee.true_factor(hu)
    models = [
        ("1 + h/4 (Hudson-Lipka)", 1.0 + hu / 4.0),
        ("3 - sqrt(4 - h) (Ramanujan I)", 3.0 - np.sqrt(4.0 - hu)),
        ("Padé [1/1] (Selmer)", eval_pq(p11, q11, hu)),
        ("Padé [2/1]", eval_pq(p21, q21, hu)),
        ("Padé [2/2] (Jacobsen-Waadeland)", eval_pq(p22, q22, hu)),
        ("Padé [3/2]", eval_pq(p32, q32, hu)),
        ("Ramanujan II", 1.0 + 3.0 * hu / (10.0 + np.sqrt(4.0 - 3.0 * hu))),
        ("f*(h) = 1 + h/(4 - h/(4 - h))", 1.0 + hu / (4.0 - hu / (4.0 - hu))),
    ]
    print("\n=== Uniform [0, 0.999999] Comparison Table ===")
    print(f"{'Model':34s}  {'f(1)':>9s}  {'max|rel|':>11s}  {'RMSE(rel)':>11s}")
    for name, pred in models:
        rel = np.abs(pred / yu - 1.0)
        print(f"{name:34s}  {float(pred[-1]):9.7f}  {float(np.max(rel)):11.4e}  {float(np.sqrt(np.mean(rel*rel))):11.4e}")

    print("\n=== Spot Check Table ===")
    print(f"{'a:b':>8s}  {'h':>10s}  {'e(f*)':>12s}  {'e(Ram2)':>12s}  {'winner':>8s}")
    for a, b in [(1, 1), (4, 3), (2, 1), (3, 1), (5, 1), (10, 1), (20, 1), (50, 1), (100, 1)]:
        hv = ((a - b) / (a + b)) ** 2
        yv = float(ee.true_factor(np.array([hv]))[0])
        fs = 1.0 + hv / (4.0 - hv / (4.0 - hv))
        fr = 1.0 + 3.0 * hv / (10.0 + math.sqrt(4.0 - 3.0 * hv))
        es = (fs - yv) / yv
        er = (fr - yv) / yv
        w = "f*" if abs(es) < abs(er) else "Ram2"
        print(f"{f'{a}:{b}':>8s}  {hv:10.6f}  {es:+12.4e}  {er:+12.4e}  {w:>8s}")

    # Exact verification of the asymptotic tail error formula for f*(h) vs Ramanujan II
    print("\n=== Exact Asymptotic Series of e(h) = f(h) - f_true(h) ===")
    c_true = [Fraction(1)]
    for k in range(1, 7):
        bb = Fraction(1)
        for j in range(k):
            bb *= Fraction(1, 2) - j
        bb /= math.factorial(k)
        c_true.append(bb * bb)
    # f*(h) = 1 + h*(4-h)/(16-5h)
    c_star = [Fraction(1)]
    for k in range(1, 7):
        val = Fraction(1, 4) * (Fraction(5, 16) ** (k - 1))
        if k >= 2:
            val -= Fraction(1, 16) * (Fraction(5, 16) ** (k - 2))
        c_star.append(val)
    for k in range(7):
        diff = c_star[k] - c_true[k]
        print(f"h^{k}: diff = {diff}  ({float(diff):+.6e})")

    # Save publication-grade figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        hp = np.unique(np.concatenate([np.linspace(0.0, 0.9, 600), 1.0 - np.geomspace(0.1, 1e-4, 900)]))
        yp = ee.true_factor(hp)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), constrained_layout=True)

        # Left: log absolute relative error
        curves = [
            (r"Padé [1/1] (Selmer)", eval_pq(p11, q11, hp), "#999999", ":", 1.4),
            (r"Ramanujan I: $3 - \sqrt{4-h}$", 3.0 - np.sqrt(4.0 - hp), "#b07d62", "-.", 1.5),
            (r"Padé [2/1]", eval_pq(p21, q21, hp), "#7f8c8d", "--", 1.5),
            (r"Padé [2/2] (Jacobsen–Waadeland)", eval_pq(p22, q22, hp), "#6c5ce7", "-.", 1.5),
            (r"Padé [3/2]", eval_pq(p32, q32, hp), "#2a9d8f", "--", 1.6),
            (r"Ramanujan II", 1.0 + 3.0 * hp / (10.0 + np.sqrt(4.0 - 3.0 * hp)), "#d1495b", "-", 1.8),
            (r"$f^*(h) = 1 + \frac{h}{4 - \frac{h}{4 - h}}$", 1.0 + hp / (4.0 - hp / (4.0 - hp)), "#145da0", "-", 2.2),
        ]
        for label, pred, color, ls, lw in curves:
            rel = np.abs(pred / yp - 1.0)
            ax1.semilogy(hp, np.maximum(rel, 1e-11), label=label, color=color, linestyle=ls, linewidth=lw)
        ax1.axhline(limit_err, color="#333333", linestyle=":", linewidth=1.0, label=r"$1 - 7\pi/22 \approx 4.023\times 10^{-4}$")
        ax1.set_xlim(0, 1.0)
        ax1.set_ylim(1e-10, 2e-2)
        ax1.set_xlabel(r"$h = ((a-b)/(a+b))^2$")
        ax1.set_ylabel("Absolute relative error")
        ax1.set_title("(a) Relative error across $h \\in [0, 0.9999]$")
        ax1.grid(True, which="both", alpha=0.25, linewidth=0.6)
        ax1.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

        # Right: signed relative error of f*(h) vs Ramanujan II
        es_p = (1.0 + hp / (4.0 - hp / (4.0 - hp)) - yp) / yp
        er_p = (1.0 + 3.0 * hp / (10.0 + np.sqrt(4.0 - 3.0 * hp)) - yp) / yp
        ax2.plot(hp, es_p * 1e4, color="#145da0", linewidth=2.1, label=r"$f^*(h)$ (0 sqrt, 9 nodes)")
        ax2.plot(hp, er_p * 1e4, color="#d1495b", linewidth=1.8, linestyle="--", label="Ramanujan II (1 sqrt, 14 nodes)")
        ax2.axhline(0, color="#222222", linewidth=0.8)
        ax2.axhline(-limit_err * 1e4, color="#333333", linestyle=":", linewidth=1.0, label=r"$-(1 - 7\pi/22)$")
        ax2.set_xlim(0, 1.0)
        ax2.set_xlabel(r"$h = ((a-b)/(a+b))^2$")
        ax2.set_ylabel(r"Signed relative error ($\times 10^{-4}$)")
        ax2.set_title(r"(b) Sign cancellation of $f^*(h)$ vs. Ramanujan II")
        ax2.grid(True, alpha=0.25, linewidth=0.6)
        ax2.legend(loc="lower left", fontsize=8.2, framealpha=0.92)

        out = Path(__file__).resolve().parent / "paper_error_compare.png"
        fig.savefig(out, dpi=180)
        plt.close(fig)
        print(f"\n[plot] saved {out}")
    except Exception as exc:
        print(f"[plot] skipped: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
