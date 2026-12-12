"""Scale training data outputs by specified input variables.

Creates a copy of all .npz files in a directory with y values multiplied
by the product of the specified scale expressions.

Scale expressions are parsed as a single infix language: ``+ - * / ^`` or ``**``,
``()`` , ``exp(...)``, ``log(...)``, variables, and floats.

Variables: N_tracers, Om, Ok, w0, wa, hrdrag.
Precedence: ``^`` / ``**`` (right) > ``*`` / ``/`` > ``+`` ``-`` ; unary ``+`` / ``-``.
Use parentheses when needed; e.g. ``(hrdrag/exp(Om))^2`` differs from
``hrdrag/exp(Om)^2`` (the latter is ``hrdrag / (exp(Om)^2)``).

An expression may be **scoped to a subset of targets** by prefixing it with
``PATTERN:`` , where PATTERN is a comma-separated list of fnmatch globs over
target names. A bare expression applies to every target (the original
behaviour). Scoping matters whenever the targets are not all the same kind of
quantity: in the bao sigma-triplet, ``sigma_DH_over_rd`` and
``sigma_DM_over_rd`` scale as 1/hrdrag but the dimensionless correlation
``rho_DH_DM`` has no hrdrag dependence at all, so scaling it would *inject* two
decades of spurious dependence into an otherwise trivial target.

Usage:
    python scale_data.py <data_dir> <expr1> [expr2 ...]

Example:
    python scale_data.py /path/to/v3 N_tracers
    python scale_data.py /path/to/v3 1/exp(Om)
    python scale_data.py /path/to/v3 'log(N_tracers)' '1/exp(Om)' 'hrdrag^2'
    python scale_data.py /path/to/v3 'sigma_*:hrdrag'
    python scale_data.py /path/to/v3 'sigma_DH_over_rd,sigma_DM_over_rd:hrdrag'

Output directory is created alongside the input directory with suffix
_{expr1}_{expr2}_scaled, the scope folded in when present. e.g.:
    /path/to/v3 -> /path/to/v3_N_tracers_scaled
    /path/to/v3 -> /path/to/v3_inv_exp_Om__scaled
    /path/to/v3 -> /path/to/v3_sigma_hrdrag_scaled

``scale_info.json`` in the output directory records the expressions verbatim.
``train.py`` copies them into the checkpoint and ``eval.py`` divides them back
out, so a model trained on scaled data is still scored in physical units.

``--sigma-cap CAP`` also caps the sigma_* labels of rows where the forecast
carries almost no information (``cap_sigma_labels``: the row's largest
``sigma * sqrt(N_tracers / N_ref)`` is brought down to CAP, N_ref being the
tracer's ``--data-release`` count). The cap is applied in physical units before
the expressions, recorded in ``scale_info.json`` as ``sigma_cap`` and carried
into the checkpoint by ``train.py``; the output directory gains ``_cap{CAP}``:
    python scale_data.py /path/to/v1 'sigma_*:hrdrag' --sigma-cap 100
    /path/to/v1 -> /path/to/v1_sigma_hrdrag_scaled_cap100
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Sequence
from fnmatch import fnmatch
from typing import Any

import numpy as np

# --- scale expression parsing / evaluation ---

ALLOWED_VARS = frozenset({"N_tracers", "Om", "Ok", "w0", "wa", "hrdrag"})
ALLOWED_FUNCS = frozenset({"exp", "log"})

_TOKEN_RE = re.compile(
    r"\s*(\*\*|\d+\.?\d*(?:[eE][-+]?\d+)?|[a-zA-Z_]\w*|[+\-*/^()])"
)


def _power_suffix_token(power: float) -> str:
    if power == 1.0:
        return ""
    if abs(power - round(power)) < 1e-9:
        return f"pow{int(round(power))}"
    return "pow" + f"{power:.6g}".replace("-", "m").replace(".", "p").replace("+", "")


def _tokenize(s: str) -> list[Any]:
    s = s.strip()
    if not s:
        raise ValueError("empty scale expression")
    tokens: list[Any] = []
    pos = 0
    while pos < len(s):
        m = _TOKEN_RE.match(s, pos)
        if not m:
            raise ValueError(
                f"Invalid token at position {pos} in scale expression {s!r}"
            )
        g = m.group(1)
        pos = m.end()
        if g == "**":
            tokens.append("**")
        elif g[0].isdigit() or (g[0] == "." and len(g) > 1 and g[1].isdigit()):
            tokens.append(float(g))
        else:
            tokens.append(g)
    tokens.append("EOF")
    return tokens


class _Parser:
    """Recursive-descent parser for infix scale expressions."""

    def __init__(self, tokens: list[Any]) -> None:
        self.toks = tokens
        self.i = 0

    def peek(self) -> Any:
        return self.toks[self.i]

    def consume(self, expected: str | None = None) -> Any:
        t = self.toks[self.i]
        if expected is not None and t != expected:
            raise ValueError(f"expected {expected!r}, got {t!r} in scale expression")
        self.i += 1
        return t

    def parse(self) -> tuple:
        node = self.parse_expr()
        if self.peek() != "EOF":
            raise ValueError(f"trailing junk in scale expression: {self.peek()!r}")
        return node

    def parse_expr(self) -> tuple:
        return self.parse_additive()

    def parse_additive(self) -> tuple:
        node = self.parse_multiplicative()
        while self.peek() in ("+", "-"):
            op = self.consume()
            right = self.parse_multiplicative()
            node = ("binop", op, node, right)
        return node

    def parse_multiplicative(self) -> tuple:
        node = self.parse_power()
        while self.peek() in ("*", "/"):
            op = self.consume()
            right = self.parse_power()
            node = ("binop", op, node, right)
        return node

    def parse_power(self) -> tuple:
        node = self.parse_unary()
        if self.peek() in ("**", "^"):
            self.consume()
            right = self.parse_power()
            node = ("binop", "**", node, right)
        return node

    def parse_unary(self) -> tuple:
        if self.peek() == "+":
            self.consume()
            return self.parse_unary()
        if self.peek() == "-":
            self.consume()
            return ("unary", "-", self.parse_unary())
        return self.parse_primary()

    def parse_primary(self) -> tuple:
        t = self.peek()
        if t == "(":
            self.consume("(")
            node = self.parse_expr()
            self.consume(")")
            return node
        if isinstance(t, float):
            self.consume()
            return ("lit", t)
        if isinstance(t, str) and t not in ("EOF",):
            self.consume()
            if t not in ALLOWED_VARS and t not in ALLOWED_FUNCS:
                raise ValueError(
                    f"unknown identifier {t!r} in scale expression "
                    f"(allowed vars: {sorted(ALLOWED_VARS)}, funcs: {sorted(ALLOWED_FUNCS)})"
                )
            if self.peek() == "(":
                if t not in ALLOWED_FUNCS:
                    raise ValueError(f"expected variable, got function call {t!r}")
                self.consume("(")
                arg = self.parse_expr()
                self.consume(")")
                return ("call", t, arg)
            if t in ALLOWED_FUNCS:
                raise ValueError(f"missing '(' after function {t!r}")
            return ("var", t)
        raise ValueError(f"unexpected token {t!r} in scale expression")


def _parse_infix(expr: str) -> tuple:
    return _Parser(_tokenize(expr)).parse()


def parse_scale_expression(expr: str) -> tuple:
    """Parse *expr* into an AST (tuple tree)."""
    e = expr.strip()
    if not e:
        raise ValueError("empty scale expression")
    return _parse_infix(e)


def _eval_ast(node: tuple, env: dict):
    """Evaluate an AST against *env*, whose values may be numpy arrays or torch tensors.

    Deliberately type-agnostic, and cheaply so: ``+ - * / **`` are already
    overloaded identically for both, and ``exp``/``log`` exist as methods on both,
    so one evaluator covers numpy and torch with no dispatch and no parallel
    implementation to keep in sync. The torch path then differentiates for free,
    which is what lets a scaled emulator sit inside a gradient-based likelihood.

    The two things that would break it, and are therefore avoided: coercing
    variables with ``np.asarray`` (severs autograd and moves CUDA tensors to host),
    and calling ``np.exp``/``np.log`` by name.
    """
    tag = node[0]
    if tag == "lit":
        return float(node[1])
    if tag == "var":
        name = node[1]
        if name not in env:
            raise KeyError(name)
        return env[name]
    if tag == "call":
        fn, child = node[1], node[2]
        arg = _eval_ast(child, env)
        if fn in ALLOWED_FUNCS:
            # Method form: ndarray.exp() does not exist, but np.exp does; tensors
            # have both. Falling back to the numpy function covers arrays and floats.
            method = getattr(arg, fn, None)
            return method() if callable(method) else getattr(np, fn)(arg)
        raise ValueError(fn)
    if tag == "unary":
        if node[1] == "-":
            return -_eval_ast(node[2], env)
        raise ValueError(node[1])
    if tag == "binop":
        op, left, right = node[1], _eval_ast(node[2], env), _eval_ast(node[3], env)
        if op == "+":
            return left + right
        if op == "-":
            return left - right
        if op == "*":
            return left * right
        if op == "/":
            return left / right
        if op == "**":
            return left ** right
        raise ValueError(op)
    raise ValueError(f"bad AST node {node!r}")


def _vars_in_ast(node: tuple) -> set[str]:
    tag = node[0]
    if tag == "lit":
        return set()
    if tag == "var":
        return {node[1]}
    if tag == "call":
        return _vars_in_ast(node[2])
    if tag == "unary":
        return _vars_in_ast(node[2])
    if tag == "binop":
        return _vars_in_ast(node[2]) | _vars_in_ast(node[3])
    return set()


def _validate_vars(vs: set[str], expr: str) -> None:
    unknown = vs - ALLOWED_VARS
    if unknown:
        raise ValueError(f"unknown variable(s) {unknown} in {expr!r}")


def variables_in_scale_expression(expr: str) -> set[str]:
    """Names of input variables referenced by this expression."""
    ast = parse_scale_expression(expr)
    vs = _vars_in_ast(ast)
    _validate_vars(vs, expr)
    return vs


def eval_scale_expression(
    expr: str, env: dict[str, np.ndarray | float]
) -> np.ndarray | float:
    """Evaluate expression with env[var] = scalar or 1d array (per training row)."""
    ast = parse_scale_expression(expr)
    vs = _vars_in_ast(ast)
    _validate_vars(vs, expr)
    for v in vs:
        if v not in env:
            raise KeyError(f"missing value for variable {v!r} in scale expression")
    return _eval_ast(ast, env)


def _ast_to_suffix(node: tuple) -> str:
    tag = node[0]
    if tag == "var":
        return node[1]
    if tag == "lit":
        v = float(node[1])
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
        return f"{v:.6g}".replace("-", "m").replace(".", "p")
    if tag == "call":
        return f"{node[1]}_{_ast_to_suffix(node[2])}"
    if tag == "unary":
        if node[1] == "-":
            return "minus_" + _ast_to_suffix(node[2])
        raise ValueError(node[1])
    if tag == "binop":
        op, a, b = node[1], node[2], node[3]
        if op == "/" and a[0] == "lit" and abs(float(a[1]) - 1.0) < 1e-15:
            return "inv_" + _ast_to_suffix(b)
        if op == "**":
            if b[0] == "lit":
                tok = _power_suffix_token(float(b[1]))
                base = _ast_to_suffix(a)
                return f"{base}_{tok}" if tok else base
            return f"{_ast_to_suffix(a)}_pow_{_ast_to_suffix(b)}"
        if op == "/":
            return f"{_ast_to_suffix(a)}_div_{_ast_to_suffix(b)}"
        if op == "*":
            return f"{_ast_to_suffix(a)}_mul_{_ast_to_suffix(b)}"
        if op == "+":
            return f"{_ast_to_suffix(a)}_plus_{_ast_to_suffix(b)}"
        if op == "-":
            return f"{_ast_to_suffix(a)}_minus_{_ast_to_suffix(b)}"
        raise ValueError(f"unhandled binop {op!r} for suffix")
    raise ValueError(node)


def scale_expression_suffix(expr: str) -> str:
    """Filesystem-safe token for one scale factor (for output paths)."""
    return _ast_to_suffix(parse_scale_expression(expr))


# --- target scoping: "PATTERN:expr" restricts a factor to matching targets ---


def split_scale_spec(spec: str) -> tuple[str | None, str]:
    """Split ``"PATTERN:expr"`` into (pattern, expr); a bare expr gives (None, expr).

    ``None`` means "every target". The expression language has no ``:`` token, so
    the first colon is an unambiguous separator.
    """
    head, sep, tail = spec.partition(":")
    if not sep:
        return None, spec.strip()
    pattern = head.strip()
    expr = tail.strip()
    if not pattern:
        raise ValueError(f"empty target pattern in scale spec {spec!r}")
    if not expr:
        raise ValueError(f"empty expression in scale spec {spec!r}")
    return pattern, expr


def targets_matching(pattern: str | None, target_names: Sequence[str]) -> list[str]:
    """Target names matched by a comma-separated list of fnmatch globs."""
    if pattern is None:
        return list(target_names)
    globs = [g.strip() for g in pattern.split(",") if g.strip()]
    matched = [t for t in target_names if any(fnmatch(t, g) for g in globs)]
    if not matched:
        raise ValueError(
            f"target pattern {pattern!r} matched none of {list(target_names)}"
        )
    return matched


def scale_spec_suffix(spec: str) -> str:
    """Filesystem-safe token for one scale spec, scope folded in."""
    pattern, expr = split_scale_spec(spec)
    tok = scale_expression_suffix(expr)
    if pattern is None:
        return tok
    scope = re.sub(r"[^A-Za-z0-9]+", "_", pattern).strip("_")
    return f"{scope}_{tok}" if scope else tok


def _stack_last(columns, like):
    """Stack per-target columns into ``(..., n_targets)``, matching *like*'s type."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.is_tensor(like):
        return torch.stack(columns, dim=-1)
    return np.stack([np.asarray(c, dtype=np.float64) for c in columns], axis=-1)


def scale_factor_matrix(
    specs: Sequence[str],
    x,
    param_names: Sequence[str],
    target_names: Sequence[str],
):
    """Per-row, per-target multiplicative factor implied by *specs*.

    *x* is ``(..., n_params)``, numpy or torch; the result is ``(..., n_targets)``
    of the same type, device and dtype, all-ones where no spec touches a target.
    Arbitrary leading dimensions are preserved, so a batched likelihood can pass
    ``(batch, samples, n_params)`` straight through.

    This is the single definition of what scaling means: ``scale_dataset`` multiplies
    by it and ``util.unscale_targets`` divides by it, so the two cannot drift apart.

    Built column-by-column and stacked rather than accumulated into a preallocated
    array, because in-place writes into a tensor that carries gradients make
    autograd refuse the backward pass.
    """
    param_names = [str(p) for p in param_names]
    target_names = [str(t) for t in target_names]

    env = {name: x[..., param_names.index(name)] for name in param_names}
    # Shape-(...) ones of x's own type/device/dtype, without branching on type.
    ones = env[param_names[0]] * 0 + 1

    columns = [None] * len(target_names)
    for spec in specs:
        pattern, expr = split_scale_spec(spec)
        needed = variables_in_scale_expression(expr)
        missing = needed - set(param_names)
        if missing:
            raise KeyError(
                f"scale spec {spec!r} needs {sorted(missing)}, "
                f"not in param_names {param_names}"
            )
        values = eval_scale_expression(expr, env)
        for t in targets_matching(pattern, target_names):
            j = target_names.index(t)
            columns[j] = values if columns[j] is None else columns[j] * values

    # `* ones` broadcasts an untouched target (or a constant expression) up to the
    # row shape, so every column stacks at the same size.
    return _stack_last([ones if c is None else c * ones for c in columns], x)


def _ast_to_latex(node: tuple, param_latex: dict[str, str]) -> str:
    tag = node[0]
    if tag == "lit":
        v = float(node[1])
        return str(int(v)) if abs(v - round(v)) < 1e-9 else str(v)
    if tag == "var":
        name = node[1]
        if name not in param_latex:
            return r"\mathrm{" + name.replace("_", r"\_") + "}"
        return param_latex[name][1:-1]
    if tag == "call":
        fn, ch = node[1], node[2]
        inner = _ast_to_latex(ch, param_latex)
        return rf"\{fn}\left({inner}\right)"
    if tag == "unary":
        ch = node[2]
        inner = _ast_to_latex(ch, param_latex)
        if ch[0] == "binop" and ch[1] in ("+", "-"):
            inner = r"\left(" + inner + r"\right)"
        return "-" + inner
    if tag == "binop":
        op, a, b = node[1], node[2], node[3]
        la, lb = _ast_to_latex(a, param_latex), _ast_to_latex(b, param_latex)
        if op == "/":
            return rf"\frac{{{la}}}{{{lb}}}"
        if op == "**":
            return rf"\left({la}\right)^{{{lb}}}"
        sym = {"+": "+", "-": "-", "*": r"\cdot "}.get(op, op)
        return rf"\left({la}\,{sym}\,{lb}\right)"
    raise ValueError(node)


def scale_expression_latex(expr: str, param_latex: dict[str, str]) -> str:
    """Math-mode LaTeX for plot labels."""
    ast = parse_scale_expression(expr)
    body = _ast_to_latex(ast, param_latex)
    return f"${body}$"


# --- sigma cap: labels where the forecast carries almost no information ---

SIGMA_CAP_DEFINITION = (
    "per row, s = max_j sigma_j * sqrt(N_tracers / N_ref) over the sigma_* targets, "
    "in physical units, with N_ref = util.ntracers(tracer, data_release); rows with "
    "s > cap have every sigma_* target multiplied by cap / s (other targets unchanged)"
)


def cap_sigma_labels(y, x, param_names, target_names, cap: float, n_ref: float):
    """Cap the sigma_* labels of rows whose forecast carries almost no information.

    Returns ``(y_capped, capped)``: a copy of *y* and the boolean mask of capped
    rows. Per row, ``s = max_j sigma_j * sqrt(N / n_ref)``; where ``s > cap``
    every sigma_* target is multiplied by ``cap / s``, so the row's largest sigma
    lands exactly on the cap and the sigma_* ratios within the row are kept.
    Non-sigma targets (rho) are untouched.

    Near a non-detection the forecast sigma climbs from O(0.01) to O(1e7) across
    small steps in cosmology. Fitting that cliff costs the network accuracy
    everywhere else, and a network that misses it predicts a small sigma, which
    claims information the design does not have. Capped, those rows teach the
    network "effectively unconstrained": at cap = 100 a row holds < ~1e-4 of the
    information of a typical row.

    *y* must be in physical units (apply the cap before any scale expression).
    """
    param_names = [str(p) for p in param_names]
    target_names = [str(t) for t in target_names]
    if "N_tracers" not in param_names:
        raise KeyError(f"the sigma cap needs N_tracers, not in {param_names}")
    sig = [j for j, t in enumerate(target_names) if t.startswith("sigma_")]
    if not sig:
        raise ValueError(f"the sigma cap needs sigma_* targets, got {target_names}")
    y = np.array(y, dtype=np.float64, copy=True)
    n = np.asarray(x, dtype=np.float64)[:, param_names.index("N_tracers")]
    s = y[:, sig].max(axis=1) * np.sqrt(n / float(n_ref))
    capped = s > cap
    y[np.ix_(capped, sig)] *= (cap / s[capped])[:, None]
    return y, capped


def _tracer_of(fname: str) -> str:
    """Tracer bin of a ``{tracer}_{split}.npz`` file (the bin may contain '_')."""
    return fname[: -len(".npz")].rsplit("_", 1)[0]


# --- batch scaling of .npz training data ---


def scale_dataset(data_dir: str, scale_exprs: list[str], sigma_cap: float | None = None,
                  data_release: str = "dr1") -> str:
    """Write ``data_dir``'s .npz files with y scaled (and optionally sigma-capped).

    With *sigma_cap*, ``cap_sigma_labels`` is applied first, in physical units,
    and the cap is recorded in ``scale_info.json`` under ``sigma_cap``. The
    output directory then ends in ``_cap{value}``.
    """
    data_dir = data_dir.rstrip("/")
    if not scale_exprs and sigma_cap is None:
        raise ValueError("give at least one scale expression or a sigma cap")
    parts = []
    if scale_exprs:
        parts.append("_".join(scale_spec_suffix(e) for e in scale_exprs) + "_scaled")
    if sigma_cap is not None:
        if not sigma_cap > 0:
            raise ValueError(f"sigma cap must be positive, got {sigma_cap}")
        parts.append(f"cap{sigma_cap:g}")
    out_dir = f"{data_dir}_{'_'.join(parts)}"
    os.makedirs(out_dir, exist_ok=True)

    npz_files = sorted(f for f in os.listdir(data_dir) if f.endswith(".npz"))
    if not npz_files:
        print(f"No .npz files found in {data_dir}")
        sys.exit(1)

    print(f"Input:  {data_dir}")
    print(f"Output: {out_dir}")
    print(f"Scale expressions: {scale_exprs}")
    if sigma_cap is not None:
        print(f"Sigma cap: {sigma_cap:g} on sigma * sqrt(N / N_{data_release})")
    print(f"Files: {len(npz_files)}")

    n_ref, capped_rows = {}, {}
    for fname in npz_files:
        d = np.load(os.path.join(data_dir, fname))
        x = d["x"]
        y = d["y"]
        param_names = [str(p) for p in d["param_names"]]
        target_names = [str(t) for t in d["target_names"]]

        if sigma_cap is not None:
            from tracer_forecast_emulator.util import ntracers

            tracer = _tracer_of(fname)
            n_ref[tracer] = float(ntracers(tracer, data_release))
            y_capped, capped = cap_sigma_labels(y, x, param_names, target_names,
                                                sigma_cap, n_ref[tracer])
            y = y_capped.astype(y.dtype)
            capped_rows[fname[: -len(".npz")]] = int(capped.sum())
            print(f"  {fname}: {int(capped.sum())} of {len(y)} rows capped")
        if not scale_exprs:
            out_path = os.path.join(out_dir, fname)
            extras = {k: d[k] for k in d.files if k not in ("x", "y")}
            np.savez(out_path, x=x, y=y, **extras)
            continue

        try:
            factor = scale_factor_matrix(scale_exprs, x, param_names, target_names)
        except (KeyError, ValueError) as exc:
            print(f"Error scaling {fname}: {exc}")
            sys.exit(1)

        y_scaled = y * factor

        out_path = os.path.join(out_dir, fname)
        # Other arrays (per-row records such as from_cosmo_samples) are copied
        # unchanged: the rows and their order are the source's.
        extras = {k: d[k] for k in d.files if k not in ("x", "y", "param_names", "target_names")}
        np.savez(
            out_path,
            x=x,
            y=y_scaled,
            param_names=d["param_names"],
            target_names=d["target_names"],
            **extras,
        )
        touched = [
            t for j, t in enumerate(target_names) if not np.allclose(factor[:, j], 1.0)
        ]
        print(
            f"  {fname}: y * {' * '.join(scale_exprs)}, shape {y.shape}, "
            f"targets scaled: {touched or 'none'}"
        )

    # Save scale info for downstream inversion (eval, etc.)
    scale_info = {"scale_expressions": scale_exprs, "source_dir": data_dir}
    if sigma_cap is not None:
        scale_info["sigma_cap"] = {
            "value": float(sigma_cap),
            "definition": SIGMA_CAP_DEFINITION,
            "data_release": data_release,
            "n_ref": n_ref,
            "capped_rows": capped_rows,
        }
    info_path = os.path.join(out_dir, "scale_info.json")
    with open(info_path, "w") as f:
        json.dump(scale_info, f, indent=2)
    print(f"Saved scale info to: {info_path}")

    print(f"\nDone. Scaled data saved to {out_dir}")
    return out_dir


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Write a copy of a training-data directory with y multiplied by "
                    "scale expressions and, optionally, the sigma_* labels capped.")
    ap.add_argument("data_dir")
    ap.add_argument("exprs", nargs="*", metavar="expr",
                    help="Infix with + - * / ^ ** ( ) exp() log() and variables, "
                         "optionally scoped as 'PATTERN:expr'. Quote tokens in the "
                         "shell if needed (e.g. 'hrdrag/log(hrdrag)').")
    ap.add_argument("--sigma-cap", type=float, default=None, metavar="CAP",
                    help="Cap the sigma_* labels where sigma * sqrt(N_tracers / N_ref) "
                         "exceeds CAP, N_ref being the tracer's --data-release count "
                         "(util.ntracers). Applied in physical units before the "
                         "expressions; recorded in scale_info.json.")
    ap.add_argument("--data-release", default="dr1", choices=["dr1", "dr2"],
                    help="Release whose tracer counts are N_ref for --sigma-cap.")
    args = ap.parse_args()

    if not os.path.isdir(args.data_dir):
        print(f"Error: {args.data_dir} is not a directory")
        sys.exit(1)
    if not args.exprs and args.sigma_cap is None:
        ap.error("give at least one expression or --sigma-cap")

    scale_dataset(args.data_dir, args.exprs, sigma_cap=args.sigma_cap,
                  data_release=args.data_release)
