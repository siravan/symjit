"""The cases of a symjit-vs-SymbAnaFis benchmark (from the SymbAnaFis v0.9.1 benchmarks: kernels of ODEs,
a robot arm, a terrain gradient with `erf`, and small controls), checked against mpmath's values in
`tests/data/symbanafis/cases.json` (see `make.py` there; `tests/symbanafis.rs` is the Rust half).

Each case is compiled from its expressions through SymPy (`compile_func`) and through Symbolica evaluators
(`compile_evaluator`), with the options that change the code, and evaluated on an array of rows and row
by row. Skipped outside a source tree (the data is not in the package)."""

import importlib.util
import json
import os
import sys
import unittest

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import convert_xor, parse_expr, standard_transformations

sys.path.insert(0, os.environ.get("SYMJIT_PYTHON_PATH",
                                  os.path.join(os.path.dirname(__file__), "..")))

from symjit import compile_evaluator, compile_func  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "data", "symbanafis", "cases.json")
HAVE_SYMBOLICA = importlib.util.find_spec("symbolica") is not None

OPTIONS = [dict(), dict(opt_level=0), dict(opt_level=3), dict(dag=True), dict(inline_math=True),
           dict(dag=True, inline_math=True), dict(inline_math_all=True), dict(enable_simd512=True),
           dict(enable_simd512=True, dag=True, inline_math=True), dict(compress=True), dict(fastmath=False),
           dict(use_simd=False), dict(ty="bytecode")]


def cases():
    with open(DATA) as f:
        return json.load(f)


def check(case, got, tag):
    """within a few units in the last place of the largest value of each output (see the Rust test)"""
    want = np.array(case["want"])
    got = np.asarray(got, dtype=float).reshape(want.shape)
    scale = np.maximum(1.0, np.abs(want).max(axis=0))
    err = np.abs(got - want) / scale
    i, j = np.unravel_index(np.argmax(err), err.shape)
    assert err[i, j] <= 1e-14, f"{case['name']} {tag}: row {i}, output {j}: {got[i, j]!r}, not {want[i, j]!r}"


@unittest.skipUnless(os.path.exists(DATA), "needs tests/data/symbanafis (a source tree)")
class SymbAnaFis(unittest.TestCase):
    def test_sympy(self):
        for case in cases():
            params = sp.symbols(case["params"])
            local = dict(zip(case["params"], params))
            eqs = [parse_expr(s, local_dict=local, transformations=standard_transformations + (convert_xor,))
                   for s in case["exprs"]]
            rows = np.array(case["rows"])
            for kw in OPTIONS:
                with self.subTest(case=case["name"], **kw):
                    f = compile_func(list(params), eqs, **kw)
                    check(case, np.array(f(*rows.T)).T, f"sympy {kw} rows")
                    check(case, [f(*row) for row in rows], f"sympy {kw} single")

    @unittest.skipUnless(HAVE_SYMBOLICA, "needs symbolica")
    def test_symbolica(self):
        # imported here: its unlicensed version aborts a second process that imports it concurrently
        from symbolica import E, Expression, S

        for case in cases():
            params = [S(p) for p in case["params"]]
            ev = Expression.evaluator_multiple([E(s) for s in case["exprs"]], params, n_cores=1, jit_compile=False)
            rows = np.array(case["rows"])
            for kw in OPTIONS:
                if kw.get("ty") == "bytecode":
                    continue
                with self.subTest(case=case["name"], **kw):
                    check(case, compile_evaluator(ev, **kw).evaluate(rows), f"symbolica {kw}")


if __name__ == "__main__":
    unittest.main()
