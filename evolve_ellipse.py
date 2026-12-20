#!/usr/bin/env python3
"""Evolve a compact approximation of the ellipse-perimeter correction factor.

Problem reduced by a hand-derived prior (no shape metadata is learned):

    h = ((a - b) / (a + b)) ** 2,       0 <= h <= 0.9999
    f(h) = C_true(h) / (pi * (a + b)) = 4*E(1 - b^2/a^2) / (pi*(1 + b/a))
    C_hat(h) = pi * (a + b) * f_hat(h)

Only f(h) is evolved, with a tiny genetic-programming expression tree.  The
algorithm uses just numpy/scipy (matplotlib is imported lazily for the optional
plot).  Run `python evolve_ellipse.py --help` for the timing and seed options.
"""

from __future__ import annotations

import argparse
import math
import time

_PROGRAM_START = time.perf_counter()

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ellipe


# ---------------------------------------------------------------------------
# Protected expression-tree representation
# ---------------------------------------------------------------------------

VALUE_LIMIT = 1.0e8
DIV_EPS = 1.0e-12
CONST_BOUND = 20.0
MAX_NODES = 55
MAX_DEPTH = 12
BINARY_OPS = ("+", "-", "*", "/")
PARSIMONY = 2.5e-5       # fitness penalty per expression-tree node
WRMS_WEIGHT = 0.03       # small tie-breaker; max relative error remains primary
BALANCED_LAMBDA = 0.05   # Top-3 score: log10(max_rel) + lambda * nodes


@dataclass(frozen=True, slots=True)
class Node:
    """An immutable expression-tree node.

    op is one of 'h' (variable), 'c' (constant), '+', '-', '*', '/', 'sqrt'.
    Binary nodes use left and right; sqrt uses left; leaves use value for 'c'.
    """

    op: str
    left: "Node | None" = None
    right: "Node | None" = None
    value: float = 0.0


H = Node("h")


def constant(value: float) -> Node:
    """Create a finite constant leaf, clipped to the global safety range."""
    v = float(value)
    if not math.isfinite(v):
        v = VALUE_LIMIT if (v > 0.0 or math.isnan(v)) else -VALUE_LIMIT
    v = min(VALUE_LIMIT, max(-VALUE_LIMIT, v))
    if v == 0.0:
        v = 0.0  # normalise -0.0
    return Node("c", value=v)


@lru_cache(maxsize=None)
def node_size(n: Node) -> int:
    if n.op in ("h", "c"):
        return 1
    if n.op == "sqrt":
        return 1 + node_size(n.left)
    return 1 + node_size(n.left) + node_size(n.right)


@lru_cache(maxsize=None)
def node_depth(n: Node) -> int:
    if n.op in ("h", "c"):
        return 1
    if n.op == "sqrt":
        return 1 + node_depth(n.left)
    return 1 + max(node_depth(n.left), node_depth(n.right))


@lru_cache(maxsize=None)
def source(n: Node) -> str:
    """Fully parenthesised, unambiguous representation (also a stable key)."""
    if n.op == "h":
        return "h"
    if n.op == "c":
        return f"{n.value:.9g}"
    if n.op == "sqrt":
        return f"sqrt({source(n.left)})"
    return f"({source(n.left)} {n.op} {source(n.right)})"


@lru_cache(maxsize=None)
def shape_key(n: Node):
    """Structure key that ignores numeric constant values."""
    if n.op == "h":
        return ("h",)
    if n.op == "c":
        return ("c",)
    if n.op == "sqrt":
        return ("sqrt", shape_key(n.left))
    return (n.op, shape_key(n.left), shape_key(n.right))


@lru_cache(maxsize=None)
def pretty(n: Node) -> str:
    """Readable infix form with only the parentheses needed for the tree."""
    prec = {"+": 1, "-": 1, "*": 2, "/": 2, "sqrt": 3}

    def go(cur: Node, parent_prec: int, side: str, parent_op: str) -> str:
        if cur.op == "h":
            return "h"
        if cur.op == "c":
            return f"{cur.value:.9g}"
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
        return f"({text})" if need else text

    return go(n, 0, "L", "")


def make_op(op: str, left: Node, right: Node | None = None) -> Node:
    """Build a node with tiny algebraic simplifications and constant folding.

    Protected semantics are respected: x - x and x / x are deliberately NOT
    simplified because protected division is not defined exactly at zero.
    """
    if op == "sqrt":
        if left.op == "c":
            return constant(math.sqrt(max(left.value, 0.0)))
        return Node("sqrt", left=left)

    if right is None:
        raise ValueError(f"binary operator {op!r} needs a right child")
    if op not in BINARY_OPS:
        raise ValueError(f"unknown operator {op!r}")

    # Canonical order for commutative operators makes duplicate detection useful.
    if op in ("+", "*") and source(left) > source(right):
        left, right = right, left

    # Constant folding, with the same protected division and overflow policy.
    if left.op == "c" and right.op == "c":
        a, b = left.value, right.value
        if op == "+":
            return constant(a + b)
        if op == "-":
            return constant(a - b)
        if op == "*":
            return constant(a * b)
        # Protected-division convention: 0/0 -> 1, tiny denominator with a
        # non-tiny numerator -> signed VALUE_LIMIT.  For all other inputs this
        # is ordinary floating-point division followed by finite clipping.
        if abs(b) >= DIV_EPS:
            return constant(a / b)
        if abs(a) < DIV_EPS:
            return constant(1.0)
        return constant(-VALUE_LIMIT if (a < 0.0) != (b < 0.0) else VALUE_LIMIT)

    if op == "+":
        if left.op == "c" and left.value == 0.0:
            return right
        if right.op == "c" and right.value == 0.0:
            return left
    elif op == "-":
        if right.op == "c" and right.value == 0.0:
            return left
        if left == right:
            return constant(0.0)
    elif op == "*":
        if (left.op == "c" and left.value == 0.0) or (
            right.op == "c" and right.value == 0.0
        ):
            return constant(0.0)
        if left.op == "c" and left.value == 1.0:
            return right
        if right.op == "c" and right.value == 1.0:
            return left
    elif op == "/":
        # With 0/0 defined as 1, x/x is exactly 1 for every x (including zero).
        # The same convention makes x/x a safe algebraic simplification.
        if left == right:
            return constant(1.0)
        if right.op == "c" and right.value == 1.0:
            return left

    return Node(op, left=left, right=right)


def _collect_factors(n: Node, out: list[Node]) -> None:
    """Flatten a product, folding safe division-by-constant into reciprocals."""
    if n.op == "*":
        _collect_factors(n.left, out)
        _collect_factors(n.right, out)
    elif n.op == "/" and n.right.op == "c" and abs(n.right.value) >= 1.0e-8:
        _collect_factors(n.left, out)
        out.append(constant(1.0 / n.right.value))
    else:
        out.append(n)


def _clean_product(n: Node) -> Node:
    factors: list[Node] = []
    _collect_factors(n, factors)
    numeric = [f.value for f in factors if f.op == "c"]
    others = [f for f in factors if f.op != "c"]
    product = 1.0
    for v in numeric:
        product *= v
    # Only fold modest constant products.  This avoids changing a tree whose
    # intermediate values would have been clipped by VALUE_LIMIT mid-product.
    if not math.isfinite(product) or abs(product) > 1000.0:
        return n
    if product == 0.0:
        return constant(0.0)
    result: Node | None = None
    if product != 1.0:
        result = constant(product)
    for f in others:
        result = f if result is None else make_op("*", result, f)
    return constant(product) if result is None else result


def _clean_sum(n: Node) -> Node:
    terms: list[tuple[int, Node]] = []
    numeric_total = 0.0

    def collect(cur: Node, sign: int) -> None:
        nonlocal numeric_total
        if cur.op == "+":
            collect(cur.left, sign)
            collect(cur.right, sign)
        elif cur.op == "-":
            collect(cur.left, sign)
            collect(cur.right, -sign)
        elif cur.op == "c":
            numeric_total += sign * cur.value
        else:
            terms.append((sign, cur))

    collect(n, 1)
    if abs(numeric_total) < 1.0e-300:
        numeric_total = 0.0
    if abs(numeric_total) > VALUE_LIMIT:
        return n
    if numeric_total != 0.0:
        # Keep the constant as a final additive term; rebuild then turns a
        # negative final term into an ordinary readable subtraction.
        terms.append((1 if numeric_total > 0.0 else -1, constant(abs(numeric_total))))
    if not terms:
        return constant(0.0)
    # Prefer starting with a positive term, avoiding an unnecessary "0 - x".
    order = sorted(range(len(terms)), key=lambda i: 0 if terms[i][0] > 0 else 1)
    result: Node | None = None
    for i in order:
        sign, term = terms[i]
        if result is None:
            result = term if sign > 0 else make_op("-", constant(0.0), term)
        else:
            result = make_op("+" if sign > 0 else "-", result, term)
    return result if result is not None else constant(0.0)


def simplify_tree(n: Node) -> Node:
    """Constant-fold and clean associative sums/products, semantics-safely.

    Besides ordinary constant folding this combines numeric factors spread over
    nested multiplications and folds a division by a nonzero constant into a
    reciprocal factor.  For example ((2*h)*3)/4 becomes 1.5*h.
    It never cancels a variable-dependent denominator, so the protected
    division convention (including 0/0 -> 1 and x/x -> 1) is preserved.
    """
    if n.op in ("h", "c"):
        return n
    if n.op == "sqrt":
        return make_op("sqrt", simplify_tree(n.left))
    left = simplify_tree(n.left)
    right = simplify_tree(n.right)
    if n.op in ("*", "/"):
        if n.op == "*":
            return _clean_product(make_op("*", left, right))
        if right.op == "c" and abs(right.value) >= 1.0e-8:
            return _clean_product(make_op("/", left, right))
        return make_op("/", left, right)
    if n.op in ("+", "-"):
        return _clean_sum(make_op(n.op, left, right))
    return make_op(n.op, left, right)


# ---------------------------------------------------------------------------
# Vectorised, protected evaluation
# ---------------------------------------------------------------------------


def _limit_value(x):
    if isinstance(x, np.ndarray):
        np.nan_to_num(x, copy=False, nan=VALUE_LIMIT, posinf=VALUE_LIMIT, neginf=-VALUE_LIMIT)
        np.clip(x, -VALUE_LIMIT, VALUE_LIMIT, out=x)
        return x
    x = float(x)
    if not math.isfinite(x):
        return VALUE_LIMIT if (x > 0.0 or math.isnan(x)) else -VALUE_LIMIT
    return min(VALUE_LIMIT, max(-VALUE_LIMIT, x))


def _protected_divide(a, b):
    """Vector/scalar division with explicit zero-safe conventions.

    Outside a radius DIV_EPS around a zero denominator this is normal division.
    At |b| < DIV_EPS: return 1 when also |a| < DIV_EPS, otherwise return the
    signed large value +/-VALUE_LIMIT.  The convention makes x/x == 1 exact,
    including at h=0, so cancelling x/x in a tree is semantics-preserving.
    """
    if isinstance(b, np.ndarray):
        small = np.abs(b) < DIV_EPS
        safe_b = np.where(small, 1.0, b)
        res = a / safe_b
        if np.any(small):
            negative = np.logical_xor(np.signbit(a), np.signbit(b))
            big = np.where(negative, -VALUE_LIMIT, VALUE_LIMIT)
            zero_val = np.where(np.abs(a) < DIV_EPS, 1.0, big)
            res = np.where(small, zero_val, res)
        return _limit_value(res)

    b = float(b)
    if abs(b) < DIV_EPS:
        negative_b = math.copysign(1.0, b) < 0.0
        if isinstance(a, np.ndarray):
            big = np.where(np.logical_xor(np.signbit(a), negative_b), -VALUE_LIMIT, VALUE_LIMIT)
            return np.where(np.abs(a) < DIV_EPS, 1.0, big)
        if abs(float(a)) < DIV_EPS:
            return 1.0
        return -VALUE_LIMIT if ((float(a) < 0.0) != negative_b) else VALUE_LIMIT
    return _limit_value(a / b)


def _evaluate(n: Node, h: np.ndarray):
    """Recursive post-order evaluation.  Leaves are scalars where possible."""
    op = n.op
    if op == "h":
        return h
    if op == "c":
        return n.value
    if op == "sqrt":
        x = _evaluate(n.left, h)
        if isinstance(x, np.ndarray):
            return np.sqrt(np.maximum(x, 0.0))
        return math.sqrt(max(float(x), 0.0))

    a = _evaluate(n.left, h)
    b = _evaluate(n.right, h)
    if op == "+":
        return _limit_value(a + b)
    if op == "-":
        return _limit_value(a - b)
    if op == "*":
        return _limit_value(a * b)

    if op == "/":
        return _protected_divide(a, b)
    raise AssertionError(f"unexpected operator {op!r}")


def evaluate(n: Node, h: np.ndarray) -> np.ndarray:
    """Evaluate a tree on a one-dimensional grid, always returning an array."""
    h = np.asarray(h, dtype=np.float64)
    with np.errstate(all="ignore"):
        out = _evaluate(n, h)
    arr = np.asarray(out, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(h.shape, float(arr), dtype=np.float64)
    return arr.reshape(h.shape)


# ---------------------------------------------------------------------------
# Samples, target, and fitness
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Data:
    h: np.ndarray
    y: np.ndarray
    w: np.ndarray


def true_factor(h: np.ndarray) -> np.ndarray:
    """f(h) = C_true / (pi*(a+b)), using scipy.special.ellipe (second kind)."""
    h = np.asarray(h, dtype=np.float64)
    s = np.sqrt(np.clip(h, 0.0, 1.0))
    q = (1.0 - s) / (1.0 + s)       # q = b/a
    m = np.clip(1.0 - q * q, 0.0, 1.0)
    return 4.0 * ellipe(m) / (np.pi * (1.0 + q))


def make_data() -> tuple[Data, np.ndarray]:
    """Training grid (weighted/dense near 1) and an independent dense holdout."""
    train_parts = [
        np.array([0.0, 1.0e-9, 1.0e-6, 1.0e-4, 1.0e-3, 0.999, 0.9999]),
        np.linspace(0.0, 0.90, 116),
        1.0 - np.geomspace(0.10, 1.0e-4, 220),   # very dense near h=1
        np.linspace(0.98, 0.9999, 72),           # extra weight near the tip
    ]
    ht = np.unique(np.round(np.concatenate(train_parts), 12))
    # Explicit importance weights: endpoints and the hard, flat near-1 region.
    gap = 1.0 - ht
    wt = np.ones_like(ht)
    wt += 2.0 * np.exp(-gap / 0.008)
    wt += 1.0 * np.exp(-ht / 0.04)
    wt[0] = 10.0
    wt[-1] = 12.0
    wt /= wt.sum()

    hold_parts = [
        np.array([0.0, 0.9999]),
        np.linspace(0.0, 0.95, 1800),
        1.0 - np.geomspace(0.05, 1.0e-4, 2000),
        np.linspace(0.97, 0.9999, 500),
    ]
    hv = np.unique(np.round(np.concatenate(hold_parts), 12))
    return Data(ht, true_factor(ht), wt), hv


@dataclass(slots=True)
class Individual:
    node: Node
    max_rel: float
    wrms: float
    fitness: float


def relative_errors(node: Node, d: Data) -> np.ndarray:
    pred = evaluate(node, d.h)
    rel = np.abs(pred / d.y - 1.0)
    if not np.all(np.isfinite(rel)):
        return np.full(d.h.shape, 1.0e12, dtype=np.float64)
    return np.minimum(rel, 1.0e12)


def assess(node: Node, d: Data) -> Individual:
    rel = relative_errors(node, d)
    mr = float(np.max(rel))
    wr = float(np.sqrt(np.sum(d.w * rel * rel)))
    fit = mr + WRMS_WEIGHT * wr + PARSIMONY * node_size(node)
    return Individual(node=node, max_rel=mr, wrms=wr, fitness=fit)


def balanced_score(ind: Individual) -> float:
    """Lower is better: log-accuracy plus an explicit simplicity price."""
    return math.log10(max(ind.max_rel, 1.0e-15)) + BALANCED_LAMBDA * node_size(ind.node)


def better_ind(a: Individual, b: Individual) -> bool:
    return (a.fitness, a.max_rel, node_size(a.node), source(a.node)) < (
        b.fitness,
        b.max_rel,
        node_size(b.node),
        source(b.node),
    )


# ---------------------------------------------------------------------------
# Constant tuning (an optional local refinement of GP's numeric leaves)
# ---------------------------------------------------------------------------


def _collect_constants(n: Node, out: list[float]) -> None:
    if n.op == "c":
        out.append(n.value)
    elif n.op == "sqrt":
        _collect_constants(n.left, out)
    elif n.op not in ("h",):
        _collect_constants(n.left, out)
        _collect_constants(n.right, out)


def _rebuild_raw(n: Node, vals: Iterator[float]) -> Node:
    """Replace constant leaves in source order, WITHOUT simplifying the tree."""
    if n.op == "c":
        return constant(next(vals))
    if n.op == "h":
        return H
    if n.op == "sqrt":
        return Node("sqrt", left=_rebuild_raw(n.left, vals))
    return Node(n.op, left=_rebuild_raw(n.left, vals), right=_rebuild_raw(n.right, vals))


def tune_constants(n: Node, d: Data, max_nfev: int = 40) -> Node:
    """Refine numeric leaves with bounded scipy.optimize.least_squares.

    Residuals are sqrt(importance_weight) * relative_error, so the endpoint
    weights from sampling directly matter.  The tree structure is untouched.
    """
    vals: list[float] = []
    _collect_constants(n, vals)
    if not vals or len(vals) > 8 or any(abs(v) > CONST_BOUND for v in vals):
        return n
    x0 = np.clip(np.asarray(vals, dtype=np.float64), -CONST_BOUND, CONST_BOUND)
    root_w = np.sqrt(d.w)

    def candidate_from(x: np.ndarray) -> Node:
        raw = _rebuild_raw(n, iter(float(v) for v in x))
        return raw

    def residual(x: np.ndarray) -> np.ndarray:
        cand = candidate_from(x)
        pred = evaluate(cand, d.h)
        rel = pred / d.y - 1.0
        rel = np.nan_to_num(rel, nan=1.0e6, posinf=1.0e6, neginf=-1.0e6)
        rel = np.clip(rel, -1.0e6, 1.0e6)
        # L2 plus a modest quartic term: the latter focuses effort on the worst
        # points (usually near h=0.9999) without optimizing a nonsmooth max.
        return np.concatenate((root_w * rel, 40.0 * rel * np.abs(rel)))

    try:
        sol = least_squares(
            residual,
            x0,
            bounds=(-CONST_BOUND, CONST_BOUND),
            x_scale="jac",
            max_nfev=max_nfev,
            ftol=1.0e-9,
            xtol=1.0e-9,
            gtol=1.0e-9,
        )
        if not np.all(np.isfinite(sol.x)):
            return n
        tuned = simplify_tree(candidate_from(np.asarray(sol.x, dtype=np.float64)))
        if node_size(tuned) <= MAX_NODES and node_depth(tuned) <= MAX_DEPTH:
            return tuned
    except (ValueError, FloatingPointError, OverflowError):
        pass
    return n


# ---------------------------------------------------------------------------
# Genetic programming operators
# ---------------------------------------------------------------------------


def _rand_const(rng: np.random.Generator) -> Node:
    pool = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0, 10.0])
    if rng.random() < 0.45:
        v = float(rng.choice(pool))
    else:
        v = float(np.exp(rng.uniform(math.log(0.05), math.log(10.0))))
        if rng.random() < 0.20:
            v = -v
    if rng.random() < 0.02:
        v = 0.0
    return constant(v)


def random_terminal(rng: np.random.Generator) -> Node:
    return H if rng.random() < 0.57 else _rand_const(rng)


def random_tree(rng: np.random.Generator, depth: int, full: bool = False) -> Node:
    """Ramped/grow tree generator; depth=0 is always a terminal."""
    if depth <= 0 or (not full and rng.random() < 0.30):
        return random_terminal(rng)
    if rng.random() < 0.13:
        return make_op("sqrt", random_tree(rng, depth - 1, full=full))
    op = str(rng.choice(BINARY_OPS))
    left = random_tree(rng, depth - 1, full=full)
    right = random_tree(rng, depth - 1, full=full)
    return make_op(op, left, right)


def subtree_at(n: Node, index: int) -> Node:
    if index == 0:
        return n
    index -= 1
    if n.op == "sqrt":
        return subtree_at(n.left, index)
    left_size = node_size(n.left)
    if index < left_size:
        return subtree_at(n.left, index)
    return subtree_at(n.right, index - left_size)


def replace_at(n: Node, index: int, new: Node) -> Node:
    """Replace subtree number `index` (preorder), rebuilding along the path."""
    if index == 0:
        return new
    index -= 1
    if n.op == "sqrt":
        return make_op("sqrt", replace_at(n.left, index, new))
    if n.op == "h" or n.op == "c":
        raise IndexError("subtree index is outside the tree")
    left_size = node_size(n.left)
    if index < left_size:
        return make_op(n.op, replace_at(n.left, index, new), n.right)
    return make_op(n.op, n.left, replace_at(n.right, index - left_size, new))


def list_internal_indices(n: Node) -> list[int]:
    out: list[int] = []

    def walk(cur: Node, start: int) -> None:
        if cur.op in ("h", "c"):
            return
        out.append(start)
        if cur.op == "sqrt":
            walk(cur.left, start + 1)
            return
        walk(cur.left, start + 1)
        walk(cur.right, start + 1 + node_size(cur.left))

    walk(n, 0)
    return out


def list_const_indices(n: Node) -> list[int]:
    out: list[int] = []

    def walk(cur: Node, start: int) -> None:
        if cur.op == "c":
            out.append(start)
        elif cur.op == "sqrt":
            walk(cur.left, start + 1)
        elif cur.op != "h":
            walk(cur.left, start + 1)
            walk(cur.right, start + 1 + node_size(cur.left))

    walk(n, 0)
    return out


def crossover(a: Node, b: Node, rng: np.random.Generator) -> Node:
    donor = subtree_at(b, int(rng.integers(node_size(b))))
    # Bias donors toward reasonably sized subtrees: the raw distribution above
    # is intentional and cheap, but hoisting a huge donor is often destructive.
    if node_size(donor) > 17 and rng.random() < 0.75:
        donor = subtree_at(b, int(rng.integers(node_size(b))))
    return replace_at(a, int(rng.integers(node_size(a))), donor)


def subtree_mutation(a: Node, rng: np.random.Generator) -> Node:
    d = int(rng.integers(0, 3))
    repl = random_tree(rng, d, full=bool(rng.integers(0, 2)))
    return replace_at(a, int(rng.integers(node_size(a))), repl)


def op_mutation(a: Node, rng: np.random.Generator) -> Node:
    internal = list_internal_indices(a)
    if not internal:
        return replace_at(a, 0, random_terminal(rng))
    idx = int(rng.choice(internal))
    old = subtree_at(a, idx)
    if old.op == "sqrt":
        return replace_at(a, idx, Node("sqrt", left=random_tree(rng, 1)))
    choices = [o for o in BINARY_OPS if o != old.op]
    new_op = str(rng.choice(choices))
    return replace_at(a, idx, make_op(new_op, old.left, old.right))


def constant_mutation(a: Node, rng: np.random.Generator) -> Node:
    cidx = list_const_indices(a)
    if not cidx:
        # Turn a random leaf into a random constant.
        leaf_nodes = [i for i in range(node_size(a)) if subtree_at(a, i).op == "h"]
        if not leaf_nodes:
            return a
        idx = int(rng.choice(leaf_nodes))
        return replace_at(a, idx, _rand_const(rng))
    idx = int(rng.choice(cidx))
    old = subtree_at(a, idx)
    scale = 0.12 + 0.18 * abs(old.value)
    v = old.value + float(rng.normal(0.0, scale))
    if rng.random() < 0.10:
        v = -v
    v = min(CONST_BOUND, max(-CONST_BOUND, v))
    return replace_at(a, idx, constant(v))


def wrap_mutation(a: Node, rng: np.random.Generator) -> Node:
    idx = int(rng.integers(node_size(a)))
    sub = subtree_at(a, idx)
    if rng.random() < 0.35:
        new = make_op("sqrt", sub)
    else:
        other = random_tree(rng, int(rng.integers(0, 2)))
        op = str(rng.choice(BINARY_OPS))
        if rng.random() < 0.5:
            new = make_op(op, sub, other)
        else:
            new = make_op(op, other, sub)
    return replace_at(a, idx, new)


def hoist_mutation(a: Node, rng: np.random.Generator) -> Node:
    all_idx = list(range(1, node_size(a)))
    if not all_idx:
        return a
    return subtree_at(a, int(rng.choice(all_idx)))


def vary(a: Node, b: Node, rng: np.random.Generator) -> Node | None:
    r = float(rng.random())
    if r < 0.50:
        child = crossover(a, b, rng)
    elif r < 0.69:
        child = subtree_mutation(a, rng)
    elif r < 0.81:
        child = op_mutation(a, rng)
    elif r < 0.92:
        child = constant_mutation(a, rng)
    elif r < 0.97:
        child = wrap_mutation(a, rng)
    else:
        child = hoist_mutation(a, rng)
    if child is None:
        return None
    if node_size(child) > MAX_NODES or node_depth(child) > MAX_DEPTH:
        return None
    return child


def tournament(population: list[Individual], rng: np.random.Generator, k: int = 4) -> Individual:
    picks = [population[int(rng.integers(len(population)))] for _ in range(k)]
    picks.sort(key=lambda ind: (ind.fitness, ind.max_rel, node_size(ind.node), source(ind.node)))
    # Weak tournament pressure: usually the best of k, sometimes second-best.
    if len(picks) > 1 and rng.random() < 0.12:
        return picks[1]
    return picks[0]


# ---------------------------------------------------------------------------
# Population manager and the generational loop
# ---------------------------------------------------------------------------


class Evolution:
    def __init__(self, data: Data, pop_size: int, rng: np.random.Generator, tune_per_gen: int):
        self.data = data
        self.pop_size = pop_size
        self.rng = rng
        self.tune_per_gen = tune_per_gen
        self.cache: dict[Node, Individual] = {}
        self.archive: dict[int, list[Individual]] = {}
        # Tune a structural shape once.  Otherwise slightly mutated copies of a
        # five-node linear fit would consume every tuning slot and starve larger,
        # more expressive shapes of their only local-constant refinement.
        self.tuned_shapes: set[object] = set()
        self.generation = 0
        self.population: list[Individual] = []

    def assess(self, n: Node) -> Individual:
        hit = self.cache.get(n)
        if hit is not None:
            return hit
        ind = assess(n, self.data)
        self.cache[n] = ind
        self._archive_add(ind)
        return ind

    def _archive_add(self, ind: Individual) -> None:
        s = node_size(ind.node)
        bucket = self.archive.setdefault(s, [])
        if any(x.node == ind.node for x in bucket):
            return
        bucket.append(ind)
        bucket.sort(key=lambda x: (x.max_rel, x.wrms, source(x.node)))
        del bucket[3:]

    def archive_front(self) -> list[Individual]:
        """Best error-vs-size Pareto front reconstructed from per-size archives."""
        front: list[Individual] = []
        best_err = float("inf")
        for s in sorted(self.archive):
            cand = min(self.archive[s], key=lambda x: (x.max_rel, x.wrms, source(x.node)))
            if cand.max_rel < best_err - 1.0e-15:
                front.append(cand)
                best_err = cand.max_rel
        return front

    def elite_reps(self, limit: int = 18) -> list[Individual]:
        """Keep both Pareto leaders and per-size stepping stones alive.

        A dominated 22-node tree can be the parent of the next accurate 9-node
        Pareto point, so selection must not consist only of the current front.
        """
        front = self.archive_front()
        if not front:
            return []
        by_size = [
            min(bucket, key=lambda x: (x.max_rel, x.wrms, source(x.node)))
            for _, bucket in sorted(self.archive.items())
        ]
        by_balance = sorted(by_size, key=lambda x: (balanced_score(x), x.max_rel, node_size(x.node)))
        chosen: list[Individual] = []
        seen: set[Node] = set()
        for ind in by_balance[: max(5, limit - 9)]:
            if ind.node not in seen:
                chosen.append(ind)
                seen.add(ind.node)
        # Retain the most accurate candidates at several complexity levels, not
        # just the nondominated front: these are the stepping stones.
        accuracy_stages = sorted(by_size, key=lambda x: (x.max_rel, node_size(x.node)))
        for ind in accuracy_stages[:5]:
            if ind.node not in seen and len(chosen) < limit:
                chosen.append(ind)
                seen.add(ind.node)
        # Always retain both ends of the trade-off.
        for ind in (front[0], front[-1], min(front, key=lambda x: x.max_rel)):
            if ind.node not in seen and len(chosen) < limit:
                chosen.append(ind)
                seen.add(ind.node)
        return chosen

    def _tune_promising(self, inds: Iterable[Individual]) -> list[Individual]:
        extras: list[Individual] = []
        if self.tune_per_gen <= 0:
            return extras
        candidates = []
        for ind in inds:
            n = ind.node
            sk = shape_key(n)
            if sk in self.tuned_shapes:
                continue
            k = len(list_const_indices(n))
            if not (1 <= k <= 8):
                continue
            if any(abs(subtree_at(n, i).value) > CONST_BOUND for i in list_const_indices(n)):
                continue
            candidates.append(ind)
        candidates.sort(key=lambda x: (x.max_rel + 0.01 * x.wrms, node_size(x.node), source(x.node)))
        done = 0
        for ind in candidates:
            if done >= self.tune_per_gen:
                break
            self.tuned_shapes.add(shape_key(ind.node))
            tuned_node = tune_constants(ind.node, self.data)
            done += 1
            if tuned_node != ind.node:
                ti = self.assess(tuned_node)
                # Keep a refinement only if it truly improves the penalised fitness.
                if ti.fitness < ind.fitness:
                    extras.append(ti)
        return extras

    def initialise(self) -> None:
        # A few transparent, generic seeds (the user-provided simple baseline and
        # low-order Padé-like guesses) give the population sensible building
        # blocks.  Ramanujan's formula is NOT a seed; it is used only for reporting.
        simple = make_op("+", constant(1.0), make_op("/", H, constant(4.0)))
        seeds = [
            H,
            constant(1.0),
            simple,
            make_op("+", constant(1.0), make_op("/", H, make_op("+", constant(4.0), H))),
            make_op("+", constant(1.0), make_op("/", H, make_op("-", constant(4.0), H))),
            make_op("+", constant(1.0), make_op("/", H, make_op("+", constant(4.0), make_op("sqrt", make_op("+", constant(1.0), H))))),
        ]
        nodes: list[Node] = []
        seen: set[Node] = set()
        for seed in seeds:
            if node_size(seed) <= MAX_NODES and seed not in seen:
                nodes.append(seed)
                seen.add(seed)
        attempts = 0
        while len(nodes) < self.pop_size and attempts < self.pop_size * 20:
            attempts += 1
            if attempts % 5 == 0:
                n = random_tree(self.rng, int(self.rng.integers(1, 3)))
            else:
                d = int(self.rng.integers(1, 6))
                n = random_tree(self.rng, d, full=(self.rng.random() < 0.20))
            if node_size(n) <= MAX_NODES and node_depth(n) <= MAX_DEPTH and n not in seen:
                nodes.append(n)
                seen.add(n)
        inds = [self.assess(n) for n in nodes]
        # A small initial constant optimisation gives the first generation a fair start.
        inds.extend(self._tune_promising(sorted(inds, key=lambda x: (x.max_rel, x.fitness))[:30]))
        self.population = self._select(inds)

    def _select(self, pool: list[Individual]) -> list[Individual]:
        reps = self.elite_reps()
        forced_nodes = {x.node for x in reps}
        uniq: dict[Node, Individual] = {}
        for ind in pool:
            old = uniq.get(ind.node)
            if old is None or better_ind(ind, old):
                uniq[ind.node] = ind
        rest = sorted(
            (ind for n, ind in uniq.items() if n not in forced_nodes),
            key=lambda x: (x.fitness, x.max_rel, node_size(x.node), source(x.node)),
        )
        n_rest = max(0, self.pop_size - len(reps))
        selected = list(reps) + rest[:n_rest]
        # If forced reps plus the rest are too few, fill with fresh random trees.
        seen = {x.node for x in selected}
        while len(selected) < self.pop_size:
            n = random_tree(self.rng, int(self.rng.integers(1, 4)))
            if node_size(n) <= MAX_NODES and n not in seen:
                selected.append(self.assess(n))
                seen.add(n)
        return selected[: self.pop_size]

    def step(self) -> Individual:
        parent_pool = self.population
        child_nodes: list[Node] = []
        seen: set[Node] = set()
        tries = 0
        target = self.pop_size
        while len(child_nodes) < target and tries < target * 9:
            tries += 1
            p1 = tournament(parent_pool, self.rng)
            p2 = tournament(parent_pool, self.rng)
            child = vary(p1.node, p2.node, self.rng)
            if child is None:
                continue
            child = simplify_tree(child)
            if node_size(child) > MAX_NODES or node_depth(child) > MAX_DEPTH:
                continue
            if child in seen:
                # One neutral-looking but new mutation often restores diversity.
                child = simplify_tree(subtree_mutation(child, self.rng))
                if node_size(child) > MAX_NODES or node_depth(child) > MAX_DEPTH or child in seen:
                    continue
            child_nodes.append(child)
            seen.add(child)
        # Add a small number of fresh immigrants; they are cheap and delay collapse.
        for _ in range(max(2, self.pop_size // 45)):
            n = random_tree(self.rng, int(self.rng.integers(1, 4)))
            if node_size(n) <= MAX_NODES and n not in seen:
                child_nodes.append(n)
                seen.add(n)

        children = [self.assess(n) for n in child_nodes]
        refined = self._tune_promising(sorted(children, key=lambda x: (x.max_rel + 0.01 * x.wrms, node_size(x.node))))
        # Ensure refined children enter the survivor pool.
        pool = list(self.population) + children + refined
        self.population = self._select(pool)
        self.generation += 1
        return min(self.population, key=lambda x: (x.fitness, x.max_rel, node_size(x.node), source(x.node)))


# ---------------------------------------------------------------------------
# Baselines, reporting, and optional figure
# ---------------------------------------------------------------------------


def baseline_nodes() -> list[tuple[str, Node]]:
    simple = make_op("+", constant(1.0), make_op("/", H, constant(4.0)))
    # Ramanujan's second approximation, exactly the formula named in the task.
    ram = make_op(
        "+",
        constant(1.0),
        make_op(
            "/",
            make_op("*", constant(3.0), H),
            make_op(
                "+",
                constant(10.0),
                make_op("sqrt", make_op("-", constant(4.0), make_op("*", constant(3.0), H))),
            ),
        ),
    )
    return [("Ramanujan II", ram), ("1 + h/4", simple)]


def holdout_metrics(n: Node, hv: np.ndarray, yv: np.ndarray) -> tuple[float, float]:
    pred = evaluate(n, hv)
    rel = np.abs(pred / yv - 1.0)
    if not np.all(np.isfinite(rel)):
        return float("inf"), float("inf")
    return float(np.max(rel)), float(np.sqrt(np.mean(rel * rel)))


def print_report(best: Individual, top3: list[Individual], data: Data, hv: np.ndarray, rng_seed: int) -> None:
    yv = true_factor(hv)
    baselines = baseline_nodes()

    print("\n" + "=" * 112)
    print(f"最终结果 | seed={rng_seed} | 训练样本={len(data.h)} | 留出样本={len(hv)} | h∈[0, 0.9999]")
    print("候选结构只由遗传编程/常数微调产生；拉马努金公式仅用于事后对照，未作为初始个体或适应度模板。")
    print("=" * 112)
    print("Top 3（超过简单基线 1+h/4 的 Pareto 候选中，按 "
          "J = log10(max_rel) + 0.05 × 节点数 升序）")
    for rank, ind in enumerate(top3, 1):
        vmax, vrmse = holdout_metrics(ind.node, hv, yv)
        print(f"\nTop {rank}:  J={balanced_score(ind):.4f}  节点数={node_size(ind.node)}  "
              f"训练 max_rel={ind.max_rel:.6e}  留出 max_rel={vmax:.6e}  留出 RMSE={vrmse:.6e}")
        print(f"  f_{rank}(h) = {pretty(ind.node)}")
        print(f"  C ≈ π(a+b) · f_{rank}(h)")

    print("\n横向对比（误差均为相对误差；RMSE 为留出集上的相对 RMSE）")
    header = "| 模型 | f(h) 或折合因子 | 节点数 | 训练 max_rel | 留出 max_rel | 留出 RMSE |"
    print(header)
    print("|---|---|---:|---:|---:|---:|")
    for rank, ind in enumerate(top3, 1):
        vmax, vrmse = holdout_metrics(ind.node, hv, yv)
        print(f"| Evolved #{rank} | {pretty(ind.node)} | {node_size(ind.node)} | "
              f"{ind.max_rel:.3e} | {vmax:.3e} | {vrmse:.3e} |")
    for name, node in baselines:
        ind = assess(node, data)
        vmax, vrmse = holdout_metrics(node, hv, yv)
        print(f"| {name} | {pretty(node)} | {node_size(node)} | "
              f"{ind.max_rel:.3e} | {vmax:.3e} | {vrmse:.3e} |")

    print("\n说明：C_true(h)=4a·E(1−b²/a²)=π(a+b)·f(h)；近似公式先算 f_hat(h)，再乘 π(a+b)。")
    print(f"      最终种群最优（含节点惩罚）: fitness={best.fitness:.6e}, max_rel={best.max_rel:.6e}, "
          f"nodes={node_size(best.node)}")
    print(f"      fitness = 训练 max_rel + {WRMS_WEIGHT} × 加权相对 RMSE + {PARSIMONY:g} × 节点数")


def try_plot(path: Path, top3: list[Individual]) -> bool:
    """Best-effort optional figure; never required for a successful run."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - depends on optional package
        print(f"[plot] matplotlib 不可用或导入失败，跳过 {path.name}：{type(exc).__name__}: {exc}")
        return False

    try:
        h = np.unique(
            np.concatenate(
                (
                    np.linspace(0.0, 0.95, 600),
                    1.0 - np.geomspace(0.05, 1.0e-4, 1100),
                    np.linspace(0.97, 0.9999, 300),
                    np.array([0.0, 0.9999]),
                )
            )
        )
        y = true_factor(h)
        items: list[tuple[str, Node]] = []
        for rank, ind in enumerate(top3, 1):
            items.append((f"Evolved #{rank} (N={node_size(ind.node)})", ind.node))
        items.extend(baseline_nodes())

        colors = ["#145da0", "#2a9d8f", "#8a5a44", "#d1495b", "#7f8c8d"]
        styles = ["-", "--", "-.", "-", "--"]
        fig, ax = plt.subplots(figsize=(10.6, 6.1), constrained_layout=True)
        for idx, (label, node) in enumerate(items):
            rel = np.abs(evaluate(node, h) / y - 1.0)
            max_rel = float(np.max(rel))
            ax.semilogy(
                h,
                np.maximum(rel, 1.0e-13),
                label=f"{label}: max {max_rel:.2e}",
                color=colors[idx % len(colors)],
                linestyle=styles[idx % len(styles)],
                linewidth=1.8 if idx < 3 else 1.45,
                alpha=0.96,
            )
        ax.set_xlim(0.0, 0.9999)
        ax.set_xlabel("h = ((a - b) / (a + b))²")
        ax.set_ylabel("absolute relative error of f(h)")
        ax.set_title("Symbolic regression for the dimensionless ellipse-perimeter factor")
        ax.grid(True, which="both", alpha=0.23, linewidth=0.6)
        ax.axvspan(0.9, 0.9999, color="#f4a261", alpha=0.08)
        ax.legend(loc="upper left", fontsize=8.5, framealpha=0.93)
        fig.savefig(path, dpi=165)
        plt.close(fig)
        print(f"[plot] 已保存 {path}")
        return True
    except Exception as exc:  # pragma: no cover - optional visual only
        print(f"[plot] 绘图失败，已跳过 {path.name}：{type(exc).__name__}: {exc}")
        return False


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="纯 Python/numpy/scipy 的椭圆周长修正因子遗传编程实验")
    parser.add_argument("--seconds", type=float, default=42.0,
                        help="总墙钟时间预算（秒，含初始化、报告与可选绘图；默认 42）")
    parser.add_argument("--population", type=int, default=340, help="种群规模（默认 340）")
    parser.add_argument("--seed", type=int, default=20261219, help="随机种子")
    parser.add_argument("--tune-per-generation", type=int, default=3,
                        help="每代最多做几次常数 least_squares 微调（默认 3，按新结构去重）")
    parser.add_argument("--no-plot", action="store_true", help="不生成 error_compare.png")
    args = parser.parse_args(argv)
    if args.seconds <= 0.0:
        parser.error("--seconds 必须大于 0")
    if args.population < 24:
        parser.error("--population 至少为 24")

    # Leave a small slice of the wall-clock budget for reporting and plotting.
    loop_deadline = _PROGRAM_START + max(0.25, args.seconds - 0.80)
    rng = np.random.default_rng(int(args.seed))
    data, hv = make_data()
    evo = Evolution(data=data, pop_size=int(args.population), rng=rng, tune_per_gen=int(args.tune_per_generation))

    print("椭圆周长：无量纲修正因子 f(h) 的遗传编程实验")
    print(f"Python 进程已运行 {time.perf_counter() - _PROGRAM_START:.2f}s；预算 {args.seconds:.1f}s；"
          f"NP={args.population}；seed={args.seed}；训练点数={len(data.h)}；p=0.9999 端权重={data.w[-1]:.4f}")
    evo.initialise()
    init_best = min(evo.population, key=lambda x: (x.fitness, x.max_rel, source(x.node)))
    print(f"[初始化] pop={len(evo.population)}  best: fitness={init_best.fitness:.6e} "
          f"max_rel={init_best.max_rel:.6e} nodes={node_size(init_best.node)} expr={pretty(init_best.node)}",
          flush=True)

    while time.perf_counter() < loop_deadline:
        best = evo.step()
        elapsed = time.perf_counter() - _PROGRAM_START
        print(
            f"[gen {evo.generation:03d} | t={elapsed:6.2f}s] "
            f"max_rel={best.max_rel:.6e} nodes={node_size(best.node):2d} "
            f"fit={best.fitness:.6e} expr={pretty(best.node)}",
            flush=True,
        )

    if evo.generation == 0:
        print("[warn] 时间预算太短，未执行完整一代；以下结果仍按当前档案报告。")

    # Build the final complexity/accuracy Pareto front from all assessed trees.
    front = evo.archive_front()
    simple_err = assess(baseline_nodes()[1][1], data).max_rel
    # Only candidates that are actually more accurate than the simple 1+h/4
    # baseline are eligible for the final Top 3.  This prevents a trivially
    # short but very inaccurate constant tree from winning on brevity alone.
    eligible = [ind for ind in front if ind.max_rel < simple_err]
    if len(eligible) < 3:
        eligible = list(front)
    ranked = sorted(eligible, key=lambda x: (balanced_score(x), x.max_rel, node_size(x.node), source(x.node)))
    top3: list[Individual] = []
    for ind in ranked:
        if all(ind.node != old.node for old in top3):
            top3.append(ind)
        if len(top3) == 3:
            break
    if len(top3) < 3:
        # Very tiny runs may not produce a three-point front; fill from archive by fitness.
        extra = sorted(evo.cache.values(), key=lambda x: (balanced_score(x), x.max_rel, node_size(x.node)))
        for ind in extra:
            if all(ind.node != old.node for old in top3):
                top3.append(ind)
            if len(top3) == 3:
                break

    all_best = min(evo.cache.values(), key=lambda x: (x.fitness, x.max_rel, node_size(x.node), source(x.node)))
    elapsed = time.perf_counter() - _PROGRAM_START
    print(f"[done] generations={evo.generation} evaluated_unique={len(evo.cache)} "
          f"elapsed={elapsed:.2f}s front_points={len(front)}", flush=True)
    print_report(all_best, top3, data, hv, args.seed)

    if not args.no_plot:
        out_png = Path(__file__).resolve().parent / "error_compare.png"
        try_plot(out_png, top3)
    print(f"总耗时（自进程内计时）：{time.perf_counter() - _PROGRAM_START:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
