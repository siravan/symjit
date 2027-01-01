"""The options `inline_math` (the SIMD kernel computes `exp`, `log`, `sin`, ... itself) and
`inline_math_all` (every kernel does) through the Python functions."""

import os
import sys
import math
import unittest

import numpy as np
import sympy as sp

sys.path.insert(0, os.environ.get("SYMJIT_PYTHON_PATH",
                                  os.path.join(os.path.dirname(__file__), "..")))

from symjit import compile_evaluator, compile_func, compile_ode  # noqa: E402

try:
    import symbolica
except ImportError:
    symbolica = None

x, y = sp.symbols("x y")
EQS = [sp.exp(x), sp.log(x), sp.sin(x * y), sp.cos(x) * sp.sinh(y), sp.cosh(x), sp.tanh(x - y),
       sp.coth(x), sp.sech(y), sp.csch(x), sp.exp(-x**2) * sp.log(1 + y**2) + sp.sin(sp.exp(sp.cos(y))),
       sp.tan(x), sp.cot(x), sp.sec(y), sp.csc(x), sp.atan(x * y), sp.atanh(y / 4), sp.tan(sp.atan(y) / 2),
       sp.erf(x - y)]
RECIPROCALS = {
    "coth": lambda v: 1 / np.tanh(v), "sech": lambda v: 1 / np.cosh(v), "csch": lambda v: 1 / np.sinh(v),
    "cot": lambda v: 1 / np.tan(v), "sec": lambda v: 1 / np.cos(v), "csc": lambda v: 1 / np.sin(v),
    "erf": np.vectorize(math.erf),
}
OPTIONS = [dict(), dict(opt_level=0), dict(opt_level=3), dict(dag=True), dict(compress=True),
           dict(enable_simd512=True), dict(enable_simd512=True, opt_level=3)]


def inputs(n=1003):
    rng = np.random.default_rng(3)
    return rng.uniform(0.1, 5, n), rng.uniform(-3, 3, n)


class InlineMath(unittest.TestCase):
    def reference(self, X, Y):
        f = sp.lambdify([x, y], EQS, modules=[RECIPROCALS, "numpy"])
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
        f = compile_func([x], [sp.sin(x), sp.cos(x), sp.tan(x), sp.cot(x), sp.sec(x), sp.csc(x)], inline_math=True)
        with np.errstate(invalid="ignore"):
            want = [np.sin(X), np.cos(X), np.tan(X), 1 / np.tan(X), 1 / np.cos(X), 1 / np.sin(X)]
            np.testing.assert_allclose(np.array(f(X)), want, rtol=1e-15)

    def test_inverse(self):
        """atan and atanh to the ends of their ranges; in complex programs, on the branch cuts, where the rows
        of the SIMD kernel must be on the side of the last rows, which the C functions compute"""
        X = np.array([0.0, -0.0, 0.3, -0.5, 1 - 2**-53, 1.0, -1.0, 1.5, -2.0, 1e300, -np.inf, np.nan, 1e-300] * 5)
        f = compile_func([x], [sp.atan(x), sp.atanh(x)], inline_math=True, verify=True)
        with np.errstate(all="ignore"):
            np.testing.assert_allclose(np.array(f(X)), [np.arctan(X), np.arctanh(X)], rtol=5e-16)
        for a in (0.5, 1.5, -0.5, -1.5, 3.0, -3.0):
            for z in (complex(a, 0.0), complex(a, -0.0), complex(0.0, a), complex(-0.0, a)):
                for kw in (dict(inline_math=True), dict(inline_math_all=True)):
                    with self.subTest(z=z, **kw):
                        g = compile_func([x], [sp.atan(x), sp.atanh(x)], dtype="complex128", **kw)
                        library = compile_func([x], [sp.atan(x), sp.atanh(x)], dtype="complex128")
                        got = np.array(g(np.full(19, z)))
                        np.testing.assert_allclose(got, np.array(library(np.full(19, z))), rtol=1e-15, atol=1e-16)

    def test_complex(self):
        """the kernels of a complex function; single points come from the C functions, unless
        `inline_math_all`"""
        X, Y = inputs()
        Z, W = (X - 2) + 1j * Y, Y / 2 - 0.4j * X
        eqs = [sp.exp(x), sp.sin(x * y), sp.cos(x) * sp.sinh(y), sp.cosh(x), sp.tanh(x - y), sp.coth(x),
               sp.sech(y), sp.csch(x), sp.exp(-x**2) * sp.log(1 + y**2) + sp.sin(sp.exp(sp.cos(y))),
               sp.tan(x), sp.cot(x), sp.sec(y), sp.csc(x), sp.atan(x * y), sp.atanh(y / 4)]
        f = sp.lambdify([x, y], eqs, modules=[RECIPROCALS, "numpy"])
        want = np.array(f(Z, W))
        for kw in OPTIONS + [dict(stable_math=True), dict(fast_complex=False)]:
            for math in ("inline_math", "inline_math_all"):
                with self.subTest(math=math, **kw):
                    f = compile_func([x, y], eqs, dtype="complex128", verify=True, **{math: True}, **kw)
                    np.testing.assert_allclose(np.array(f(Z, W)), want, rtol=1e-12, atol=1e-13)
                    g = compile_func([x, y], eqs, dtype="complex128", **kw)
                    one, library = np.array(f(Z[0], W[0])), np.array(g(Z[0], W[0]))
                    if math == "inline_math":
                        np.testing.assert_array_equal(one, library)
                    else:
                        np.testing.assert_allclose(one, library, rtol=1e-12, atol=1e-13)

    def test_complex_logarithm(self):
        X, Y = inputs()
        Z = np.concatenate([X * np.exp(1j * Y), np.exp(1j * Y), -X + 0j])
        want = np.log(Z)
        for math in ("inline_math", "inline_math_all"):
            with self.subTest(math=math):
                f = compile_func([x], [sp.log(x)], dtype="complex128", verify=True, **{math: True})
                points = np.array([f(z) for z in Z[::50]]).ravel()
                for got, exact in [(np.array(f(Z)).ravel(), want), (points, want[::50])]:
                    np.testing.assert_allclose(got.imag, exact.imag, rtol=1e-15)
                    # (numpy's own error next to |z| = 1 is of the size of 1e-16)
                    np.testing.assert_allclose(got.real, exact.real, rtol=1e-15, atol=3e-16)

    @unittest.skipIf(symbolica is None, "needs symbolica")
    def test_symbolica(self):
        """functions of a dot product, whose names have a namespace (`symbolica::csch`), in a complex
        evaluator: of real vectors, of vectors not known to be real, of complex ones"""
        v = [symbolica.E(f"v{i}") for i in range(6)]
        dot = v[0] * v[1] + v[2] * v[3] + v[4] * v[5]
        rng = np.random.default_rng(5)
        real = rng.uniform(0.1, 1.5, (203, 6)).astype(complex)
        mixed = real.copy()
        mixed[::5, 0] += 0.25j
        functions = {
            "exp": np.exp, "log": np.log, "sin": np.sin, "cos": np.cos, "tan": np.tan, "sinh": np.sinh,
            "cosh": np.cosh, "tanh": np.tanh, "coth": lambda z: 1 / np.tanh(z), "sech": lambda z: 1 / np.cosh(z),
            "csch": lambda z: 1 / np.sinh(z), "cot": lambda z: 1 / np.tan(z), "sec": lambda z: 1 / np.cos(z),
            "csc": lambda z: 1 / np.sin(z), "atan": np.arctan,
        }
        for name, f in functions.items():
            for marked in (False, True):
                for direct in (False, True):
                    with self.subTest(name=name, marked=marked, direct=direct):
                        e = symbolica.E(f"{name}(d)").replace(symbolica.E("d"), dot).evaluator(v, jit_compile=False)
                        if marked:
                            e.set_real_params(list(range(6)))
                        g = compile_evaluator(e, dtype="complex128", inline_math=True, verify=True, direct=direct)
                        for X in [real] if marked else [real, mixed]:
                            d = X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3] + X[:, 4] * X[:, 5]
                            got = np.array(g.evaluate_complex(X)).ravel()
                            np.testing.assert_allclose(got, f(d), rtol=1e-13)

    def test_ode(self):
        t = sp.Symbol("t")
        f = compile_ode(t, [x, y], [sp.sin(y) * sp.exp(-x), sp.tanh(x)], inline_math_all=True)
        got = f(0.0, [0.7, 0.4])
        np.testing.assert_allclose(got, [np.sin(0.4) * np.exp(-0.7), np.tanh(0.7)], rtol=1e-15)


if __name__ == "__main__":
    unittest.main()
