"""Complex expm1 and log1p: accuracy against mpmath (60 digits) and special values.

Until 2.29.6 symjit had expm1 and log1p for real numbers only, and a complex program calling them
failed to compile ("op_code cplx_expm1 is not found"). The error is measured as |got - exact| / |exact|
in units of 2^-52 (the complex relative error), on points from |z| = 1e-300 to large arguments, through
the Composer (scalar and SIMD kernels, several options) and the bytecode interpreter.

Set SYMJIT_PYTHON_PATH to test another build of the package.
"""

import cmath
import math
import os
import sys
import unittest
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("SYMJIT_PYTHON_PATH", os.path.join(HERE, "..")))

from symjit import Composer, compile_composer  # noqa: E402

try:
    import mpmath as mp
except ImportError:  # pragma: no cover
    mp = None

OPTIONS = [dict(), dict(fastmath=False), dict(use_simd=False, opt_level=0), dict(ty="bytecode")]
BOUND = 4.0     # in 2^-52, complex relative error


def compiled(op, **options):
    cp = Composer(1, 1)
    cp.assign(cp.out(0), getattr(cp, op)(cp.arg(0)))
    return compile_composer(cp, dtype="complex128", **options)


def points():
    r = np.random.default_rng(7)
    n = 200
    # small: |z| from 1e-300 to 0.1, any direction (where exp(z) - 1 and log(1 + z) cancel)
    mag = 10.0 ** r.uniform(-300, -1, n)
    ang = r.uniform(-math.pi, math.pi, n)
    small = mag * np.exp(1j * ang)
    # moderate and large arguments
    moderate = r.uniform(-5, 5, n) + 1j * r.uniform(-5, 5, n)
    large = r.uniform(-700, 700, n // 4) + 1j * r.uniform(-1e3, 1e3, n // 4)
    # the axes
    axes = np.concatenate([r.uniform(-0.5, 0.5, 20) + 0j, 1j * r.uniform(-0.5, 0.5, 20)])
    return np.concatenate([small, moderate, large, axes])


def error(got, exact):
    exact = complex(exact)
    if exact == 0:
        return 0.0 if got == 0 else math.inf
    return abs(complex(got) - exact) / abs(exact) / 2.0 ** -52


@unittest.skipIf(mp is None, "needs mpmath")
class Accuracy(unittest.TestCase):
    def check(self, op, ref, pts):
        mp.mp.dps = 60
        exact = [ref(mp.mpc(complex(z))) for z in pts]
        for options in OPTIONS:
            with self.subTest(op=op, options=options):
                f = compiled(op, **options)
                got = f.evaluate_complex(pts.reshape(-1, 1)).ravel()
                errs = [error(g, e) for g, e in zip(got, exact)]
                k = int(np.argmax(errs))
                self.assertLessEqual(errs[k], BOUND, f"{op}({pts[k]!r}) = {got[k]!r}, exact {complex(exact[k])!r}")

    def test_expm1(self):
        pts = points()
        # exp overflows past re z ≈ 709.78; keep the large points within range
        self.check("expm1", mp.expm1, pts[pts.real < 700])

    def test_log1p(self):
        pts = points()
        # away from the branch point -1, where the relative error of re(log1p) grows without bound
        self.check("log1p", mp.log1p, pts[np.abs(pts + 1) > 1e-3])


class SpecialValues(unittest.TestCase):
    def values(self, op, zs):
        f = compiled(op, use_simd=False)
        return [complex(f(z)[0][0]) if np.ndim(f(z)) else complex(f(z)) for z in zs]

    def test_zero_and_real_axis(self):
        warnings.simplefilter("ignore")
        for op, real in (("expm1", math.expm1), ("log1p", math.log1p)):
            for x in (0.0, -0.0, 1e-300, -1e-20, 0.25, -0.75, 3.0):
                for y in (0.0, -0.0):
                    (got,) = self.values(op, [complex(x, y)])
                    with self.subTest(op=op, z=complex(x, y)):
                        self.assertEqual(got.real, real(x))
                        self.assertEqual(got.imag, y)
                        self.assertEqual(math.copysign(1, got.imag), math.copysign(1, y))

    def test_like_exp_and_log_far_from_zero(self):
        for z in (2 + 3j, -4 - 1j, 30 + 0.5j, -1 + 1e-300j):
            (e,) = self.values("expm1", [z])
            (l,) = self.values("log1p", [z])
            with self.subTest(z=z):
                self.assertTrue(cmath.isclose(e, cmath.exp(z) - 1, rel_tol=1e-14))
                self.assertTrue(cmath.isclose(l, cmath.log(1 + z), rel_tol=1e-14))

    def test_non_finite(self):
        warnings.simplefilter("ignore")
        (e,) = self.values("expm1", [complex(-math.inf, 1.0)])
        self.assertEqual(e.real, -1.0)
        (e,) = self.values("expm1", [complex(math.nan, 1.0)])
        self.assertTrue(math.isnan(e.real))
        (l,) = self.values("log1p", [complex(math.inf, 1.0)])
        self.assertEqual(l.real, math.inf)
        (l,) = self.values("log1p", [complex(-1.0, 0.0)])
        self.assertEqual(l.real, -math.inf)


if __name__ == "__main__":
    unittest.main()
