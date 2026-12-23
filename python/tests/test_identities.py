"""Identities between transcendental functions (sin(z)^2 + cos(z)^2 = 1, ln(exp(z)) = z, cosh(iz) = cos(z),
...) at random points, for combinations of options: real and complex, SIMD and scalar kernels,
`fast_complex` on and off, the functions called or computed in the kernels (`inline_math`,
`inline_math_all`), each with the options that change the kernels' code. The identities are those of
`examples/identities.py`.

SYMJIT_IDENTITIES_SEED sets the seed of the random points, SYMJIT_IDENTITIES_POINTS their number.
"""

import importlib.util
import itertools
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("SYMJIT_PYTHON_PATH", os.path.join(HERE, "..")))

from symjit import compile_composer  # noqa: E402

EXAMPLE = os.path.join(HERE, "..", "..", "examples", "identities.py")
if not os.path.exists(EXAMPLE):
    raise unittest.SkipTest("examples/identities.py is not here")
spec = importlib.util.spec_from_file_location("identities", EXAMPLE)
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)

POINTS = int(os.environ.get("SYMJIT_IDENTITIES_POINTS", "203"))  # odd: some rows are left for the scalar kernel

MATH = [{}, {"inline_math": True}, {"inline_math_all": True}]
SIMD = [{"use_simd": True}, {"use_simd": True, "enable_simd512": True}, {"use_simd": False}]
FAST = [{"fast_complex": True}, {"fast_complex": False}]
OTHER = [{"opt_level": 0}, {"opt_level": 1}, {"opt_level": 2}, {"opt_level": 3}, {"opt_level": 2, "promote": True},
         {"dag": True}, {"compress": True}, {"stable_math": True}, {"simd_branch": False}, {"direct": False},
         {"fastmath": False}]


class Identities(unittest.TestCase):
    def check(self, f, z, dtype):
        """the points as a matrix, and some of them one by one"""
        table = example.identities(dtype)
        single = [example.errors(f, z[i:i + 1]) for i in range(0, len(z), max(1, len(z) // 12))]
        for how, e in ("matrix", example.errors(f, z)), ("single points", np.max(single, axis=0)):
            wrong = [f"{table[i][0]}: {e[i]:.1e}" for i in np.flatnonzero(~(e <= example.TOLERANCE))]
            self.assertFalse(wrong, how)

    def run_all(self, dtype, fast):
        program = example.program(dtype)
        z = example.points(dtype, POINTS)
        for parts in itertools.product(MATH, SIMD, fast, OTHER):
            options = {k: v for part in parts for k, v in part.items()}
            with self.subTest(dtype=dtype, **options):
                self.check(compile_composer(program, dtype=dtype, verify=True, **options), z, dtype)

    def test_real(self):
        self.run_all("float64", [{}])

    def test_complex(self):
        self.run_all("complex128", FAST)

    def test_threads(self):
        """enough rows for several threads"""
        for dtype, math in itertools.product(("float64", "complex128"), MATH):
            with self.subTest(dtype=dtype, **math):
                f = compile_composer(example.program(dtype), dtype=dtype, use_threads=True, **math)
                self.check(f, example.points(dtype, 5003, example.SEED + 1), dtype)

    def test_bytecode(self):
        for dtype, math in itertools.product(("float64", "complex128"), MATH):
            with self.subTest(dtype=dtype, **math):
                f = compile_composer(example.program(dtype), dtype=dtype, ty="bytecode", **math)
                self.check(f, example.points(dtype, POINTS), dtype)

    def test_the_test(self):
        """a wrong function does not pass"""
        class Wrong:
            def __init__(self, f):
                self.f = f

            def evaluate(self, z):
                out = self.f.evaluate(z)
                out[7, ::2] += 1e-12 * (1 + np.abs(out[7, ::2]))
                return out

        f = compile_composer(example.program("float64"))
        e = example.errors(Wrong(f), example.points("float64", POINTS))
        self.assertTrue((e > example.TOLERANCE).all())


if __name__ == "__main__":
    unittest.main()
