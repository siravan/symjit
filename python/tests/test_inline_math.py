"""The options `inline_math` (the SIMD kernel computes `exp`, `log`, `sin`, ... itself) and
`inline_math_all` (every kernel does) through the Python functions."""

import os
import sys
import unittest

import numpy as np
import sympy as sp

sys.path.insert(0, os.environ.get("SYMJIT_PYTHON_PATH",
                                  os.path.join(os.path.dirname(__file__), "..")))

from symjit import compile_func, compile_ode  # noqa: E402

x, y = sp.symbols("x y")
EQS = [sp.exp(x), sp.log(x), sp.sin(x * y), sp.cos(x) * sp.sinh(y), sp.cosh(x), sp.tanh(x - y),
       sp.coth(x), sp.sech(y), sp.csch(x), sp.exp(-x**2) * sp.log(1 + y**2) + sp.sin(sp.exp(sp.cos(y)))]
OPTIONS = [dict(), dict(opt_level=0), dict(opt_level=3), dict(dag=True), dict(compress=True),
           dict(enable_simd512=True), dict(enable_simd512=True, opt_level=3)]


def inputs(n=1003):
    rng = np.random.default_rng(3)
    return rng.uniform(0.1, 5, n), rng.uniform(-3, 3, n)


class InlineMath(unittest.TestCase):
    def reference(self, X, Y):
        f = sp.lambdify([x, y], EQS, modules=[{"coth": lambda v: 1 / np.tanh(v), "sech": lambda v: 1 / np.cosh(v),
                                               "csch": lambda v: 1 / np.sinh(v)}, "numpy"])
        return np.array(f(X, Y))

    def test_values(self):
        X, Y = inputs()
        want = self.reference(X, Y)
        for kw in OPTIONS:
            for math in ("inline_math", "inline_math_all"):
                with self.subTest(math=math, **kw):
                    f = compile_func([x, y], EQS, verify=True, **{math: True}, **kw)
                    got = np.array(f(X, Y))
                    np.testing.assert_allclose(got, want, rtol=2e-14, atol=1e-15)

    def test_all_kernels_agree(self):
        """a row of an array and a single point (`inline_math_all`), bit for bit"""
        X, Y = inputs(203)
        for kw in OPTIONS:
            with self.subTest(**kw):
                f = compile_func([x, y], EQS, inline_math_all=True, **kw)
                rows = np.array(f(X, Y)).T
                points = np.array([f(a, b) for a, b in zip(X, Y)])
                np.testing.assert_array_equal(rows, points)

    def test_large_arguments(self):
        X = np.array([0.5, 1e12, 1.0, 1e300, -2.0, 1e9, np.nan, 3.0, 2.0**30, 0.1, 0.2] * 5)
        f = compile_func([x], [sp.sin(x), sp.cos(x)], inline_math=True)
        with np.errstate(invalid="ignore"):
            np.testing.assert_allclose(np.array(f(X)), [np.sin(X), np.cos(X)], rtol=1e-15)

    def test_complex(self):
        """the SIMD kernel of a complex function; single points still come from the C functions"""
        X, Y = inputs()
        Z, W = (X - 2) + 1j * Y, Y / 2 - 0.4j * X
        eqs = [sp.exp(x), sp.sin(x * y), sp.cos(x) * sp.sinh(y), sp.cosh(x), sp.tanh(x - y), sp.coth(x),
               sp.sech(y), sp.csch(x), sp.exp(-x**2) * sp.log(1 + y**2) + sp.sin(sp.exp(sp.cos(y)))]
        f = sp.lambdify([x, y], eqs, modules=[{"coth": lambda v: 1 / np.tanh(v), "sech": lambda v: 1 / np.cosh(v),
                                               "csch": lambda v: 1 / np.sinh(v)}, "numpy"])
        want = np.array(f(Z, W))
        for kw in OPTIONS + [dict(stable_math=True), dict(fast_complex=False)]:
            for math in ("inline_math", "inline_math_all"):
                with self.subTest(math=math, **kw):
                    f = compile_func([x, y], eqs, dtype="complex128", verify=True, **{math: True}, **kw)
                    np.testing.assert_allclose(np.array(f(Z, W)), want, rtol=1e-12, atol=1e-13)
                    g = compile_func([x, y], eqs, dtype="complex128", **kw)
                    np.testing.assert_array_equal(np.array(f(Z[0], W[0])), np.array(g(Z[0], W[0])))

    def test_ode(self):
        t = sp.Symbol("t")
        f = compile_ode(t, [x, y], [sp.sin(y) * sp.exp(-x), sp.tanh(x)], inline_math_all=True)
        got = f(0.0, [0.7, 0.4])
        np.testing.assert_allclose(got, [np.sin(0.4) * np.exp(-0.7), np.tanh(0.7)], rtol=1e-15)


if __name__ == "__main__":
    unittest.main()
