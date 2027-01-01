"""`stable_math=True`: range-safe complex division, abs, sqrt and negative powers.

The Rust test `tests/stable_math.rs` covers the native kernels in detail; this test adds the
Python API, `ty="bytecode"`, `ty="amd-sse"` and AVX-512 (`enable_simd512`), each compared with
exact results and, in the normal range, with the default code bit for bit.
"""

import cmath
import math
import os
import platform
import sys
import unittest
import warnings
from fractions import Fraction

import numpy as np
import sympy as sp

sys.path.insert(0, os.environ.get("SYMJIT_PYTHON_PATH", os.path.join(os.path.dirname(__file__), "..")))

from symjit import compile_func

x, y = sp.symbols("x y")
EQS = [x / y, 1 / y, sp.Abs(x), sp.sqrt(x), y**-2]

TINY = 5e-324
EXTREME = [
    (1e308 + TINY * 1j, 1 + 0j),
    (3e200 + 4e200j, 1e200 - 2e200j),
    (1e-200 + 1e200j, 1e200 + 1e-200j),
    (TINY + TINY * 1j, 1e308 + 1e308j),
    (3e-320 + 4e-320j, 1e-320 - 2e-320j),
    (-4 + 1e-300j, 1e160 + 1e160j),
    (1e300 + 1e-300j, 1e-160 - 1e-160j),
]


def exact_div(a, b):
    p, q, r, s = map(Fraction, (a.real, a.imag, b.real, b.imag))
    den = r * r + s * s
    return (p * r + q * s) / den, (q * r - p * s) / den


def to_float(f):
    try:
        return float(f)
    except OverflowError:
        return math.inf if f > 0 else -math.inf


def close(got, re, im, ulps):
    got = complex(got)
    mag = max(abs(re), abs(im))
    if math.isinf(mag):  # an overflowing result: the infinite components must match
        return all(g == e for g, e in [(got.real, re), (got.imag, im)] if math.isinf(e))
    tol = ulps * (mag * 2.0**-52 if mag >= 2.0**-1022 else 0.0) + 4 * TINY
    return abs(got.real - re) <= tol and abs(got.imag - im) <= tol


def reference_sqrt(z):
    e = math.frexp(max(abs(z.real), abs(z.imag)))[1] // 2
    zs = complex(math.ldexp(z.real, -2 * e), math.ldexp(z.imag, -2 * e))
    w = cmath.sqrt(zs)
    t = math.ldexp(abs(w.real) if z.real >= 0 else abs(w.imag), e)
    u = z.imag / (2 * t)
    return complex(t, u) if z.real >= 0 else complex(abs(u), math.copysign(t, z.imag))


class StableMath(unittest.TestCase):
    def kernels(self):
        yield "native", dict(ty="native")
        yield "native simd512", dict(ty="native", enable_simd512=True)
        yield "bytecode", dict(ty="bytecode")
        if platform.machine() in ("x86_64", "AMD64"):   # x86 code runs on x86 only
            yield "amd-sse", dict(ty="amd-sse")

    def evaluate(self, options, points, stable, fast_complex, vectorized):
        with warnings.catch_warnings():     # `amd-sse` is deprecated: asked for on purpose
            warnings.simplefilter("ignore", DeprecationWarning)
            f = compile_func(
                [x, y], EQS, dtype="complex128", fastmath=False, stable_math=stable, fast_complex=fast_complex,
                **options
            )
        if vectorized:
            X = np.array([a for a, _ in points])
            Y = np.array([b for _, b in points])
            return np.array(f(X, Y)).T
        return np.array([f(a, b) for a, b in points])

    def test_extreme_values(self):
        for name, options in self.kernels():
            for fast_complex in [True, False]:
                for vectorized in [False, True]:
                    res = self.evaluate(options, EXTREME, True, fast_complex, vectorized)
                    for (a, b), outs in zip(EXTREME, res):
                        what = f"{name} fast_complex={fast_complex} vectorized={vectorized} x={a} y={b}"
                        q = [to_float(v) for v in exact_div(a, b)]
                        r = [to_float(v) for v in exact_div(1 + 0j, b)]
                        self.assertTrue(close(outs[0], *q, 4), f"{what}: x/y = {outs[0]}, exact {q}")
                        self.assertTrue(close(outs[1], *r, 4), f"{what}: 1/y = {outs[1]}, exact {r}")
                        self.assertTrue(close(outs[2], math.hypot(a.real, a.imag), 0.0, 2), f"{what}: |x| = {outs[2]}")
                        w = reference_sqrt(a)
                        self.assertTrue(close(outs[3], w.real, w.imag, 4), f"{what}: sqrt(x) = {outs[3]}, ref {w}")

    def test_normal_range_bits(self):
        # not `amd-sse`: its default code uses formulas without FMA, the stable code the
        # FMA formulas of the AVX kernels (SSE is deprecated)
        rng = np.random.default_rng(7)
        n = 300
        X = (rng.normal(size=n) + 1j * rng.normal(size=n)) * 10.0 ** rng.uniform(-30, 30, n)
        Y = (rng.normal(size=n) + 1j * rng.normal(size=n)) * 10.0 ** rng.uniform(-30, 30, n)
        points = list(zip(X, Y))
        for name, options in self.kernels():
            if name == "amd-sse":
                continue
            for fast_complex in [True, False]:
                for vectorized in [False, True]:
                    a = self.evaluate(options, points, False, fast_complex, vectorized)
                    b = self.evaluate(options, points, True, fast_complex, vectorized)
                    # y**-2 takes the reciprocal first, which changes its rounding
                    self.assertTrue(
                        np.array_equal(a[:, :4], b[:, :4], equal_nan=True),
                        f"{name} fast_complex={fast_complex} vectorized={vectorized}",
                    )

    def test_negative_powers(self):
        # |y|^2 overflows (or underflows) while y^-2 is representable
        for name, options in self.kernels():
            for dtype, ys in [("float64", [1e155, -3e160, 1e-155]), ("complex128", [1e155 + 1e155j, 8e-155 + 8e-155j])]:
                f = compile_func([y], [y**-2, y**-3], dtype=dtype, stable_math=True, fastmath=False, **options)
                for v in ys:
                    got = f(v)
                    for k, g in zip([2, 3], got):
                        # exact: (1/v)^k
                        re, im = exact_div(1 + 0j, complex(v))
                        p, q = Fraction(1), Fraction(0)
                        for _ in range(k):
                            p, q = p * re - q * im, p * im + q * re
                        e = complex(to_float(p), to_float(q))
                        self.assertTrue(close(g, e.real, e.imag, 16), f"{name} {dtype}: {v}**-{k} = {g}, exact {e}")

    def test_infinite_divisor(self):
        """a finite number over an infinite one is 0 (it was NaN: the scale factor is 0, and inf * 0); infinity
        over infinity and NaN operands stay NaN"""
        inf, nan = math.inf, math.nan
        infinite = [complex(inf, inf), complex(-inf, 2), complex(0, inf), complex(1e300, -inf), complex(-inf, -inf)]
        finite = [1 + 2j, 0j, 1e308 - 1e308j, 5e-324 + 0j]
        others = [(complex(inf, 1), infinite[0]), (complex(1, -inf), infinite[1]), (complex(nan, 1), infinite[2]),
                  (complex(nan, 1), 2 + 1j), (1 + 1j, complex(nan, 1)), (1 + 1j, complex(1, nan)),
                  (1 + 1j, complex(nan, nan))]
        points = [(a, b) for a in finite for b in infinite] + others
        X, Y = np.array([a for a, _ in points]), np.array([b for _, b in points])
        eqs = [x / y, 1 / y, y**-2, -7 / y, 2.5 / y, sp.exp(x / y), sp.exp(1 / y), sp.exp(3 / y)]
        n = len(finite) * len(infinite)
        for name, options in self.kernels():
            for fast_complex in [True, False]:
                for opt_level in [0, 1, 2, 3]:
                    f = compile_func([x, y], eqs, dtype="complex128", stable_math=True, fast_complex=fast_complex,
                                     opt_level=opt_level, **options)
                    for how in ("vectorized", "scalar"):
                        with np.errstate(all="ignore"):
                            res = np.array(f(X, Y)) if how == "vectorized" else np.array([f(a, b) for a, b in points]).T
                        what = f"{name} fast_complex={fast_complex} opt_level={opt_level} {how}"
                        np.testing.assert_array_equal(res[:5, :n], 0, what)
                        np.testing.assert_array_equal(res[5:, :n], 1, what)
                        self.assertTrue(np.isnan(res[0, n:]).all(), f"{what}: {res[0, n:]}")
                        self.assertTrue(np.isnan(res[1:5, n + 4 :]).all(), f"{what}: {res[1:5, n + 4:]}")

    def test_overflowing_functions(self):
        """1/cosh(z) and others where cosh z overflows, also for real z, whose imaginary part is a zero"""
        z = np.array([complex(a, b) for a in (356.0, 709.0, 711.0, 1000.0, 1e300) for b in (0.0, -0.0, 0.5, -2.0)])
        eqs = [1 / sp.cosh(x), 1 / sp.sinh(x), 1 / (sp.exp(x) - 1), sp.exp(-x) / (1 + sp.exp(-x)), 3 / sp.exp(x)]
        small = np.exp(-z)
        want = [2 * small, 2 * small, small, small, 3 * small]
        for name, options in self.kernels():
            for fast_complex in [True, False]:
                for math_options in [dict(), dict(inline_math=True), dict(inline_math_all=True)]:
                    f = compile_func([x], eqs, dtype="complex128", stable_math=True, fast_complex=fast_complex,
                                     **options, **math_options)
                    for res in (np.array(f(z)), np.array([f(a) for a in z]).T):
                        for part in ("real", "imag"):
                            np.testing.assert_allclose(getattr(res, part), getattr(np.array(want), part), rtol=1e-12,
                                                       atol=1e-305, err_msg=f"{name} {fast_complex} {math_options}")

    def test_exp_of_large_real_numbers(self):
        """the zero imaginary part stays one, with its sign, where exp, sinh and cosh overflow (inf * sin 0)"""
        for v in (1.0, -1.0, 1000.0, -1000.0, math.inf, -math.inf):
            for zero in (0.0, -0.0):
                got = compile_func([x], [sp.exp(x), sp.sinh(x), sp.cosh(x)], dtype="complex128")(complex(v, zero))
                with np.errstate(all="ignore"):
                    want = [np.exp(v), np.sinh(v), np.cosh(v)]
                np.testing.assert_allclose([g.real for g in got], want, rtol=1e-15)
                signs = [zero, zero, zero * math.copysign(1, v)]
                np.testing.assert_array_equal([g.imag for g in got], 0)
                np.testing.assert_array_equal(np.signbit([g.imag for g in got]), np.signbit(signs), f"{v} {zero}")


if __name__ == "__main__":
    unittest.main()
