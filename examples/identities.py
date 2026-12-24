"""Identities between transcendental functions, for random arguments: sin(z)^2 + cos(z)^2 = 1,
ln(exp(z)) = z, cosh(iz) = cos(z), ...

    python identities.py                                  # real
    python identities.py --dtype=complex128               # complex
    python identities.py --inline_math                    # the functions computed in the SIMD kernel
    python identities.py --dtype=complex128 --no-simd --no-fast_complex --inline_math_all

One program has both sides of every identity as outputs, and an argument for each. It is written with
Composer, which compiles what it is given: SymPy would turn cosh(I*x) into cos(x) before symjit sees it.
The points are evaluated as a matrix and one by one. In a complex program some points are real numbers
(alone, in groups and among complex ones), because the kernels have a shorter way for them.

SYMJIT_IDENTITIES_SEED sets the seed of the random points. python/tests/test_identities.py runs the
identities with many combinations of options.
"""
import os

import numpy as np

# A side may be off by TOLERANCE * (1 + |its value|); the largest errors seen are near 1e-15.
TOLERANCE = 1e-14

SEED = int(os.environ.get("SYMJIT_IDENTITIES_SEED", "1"))


class Num:
    """a value of a Composer program, with operators"""

    def __init__(self, cp, slot):
        self.cp, self.slot = cp, slot

    def _new(self, slot):
        return Num(self.cp, slot)

    def _slot(self, x):
        return x.slot if isinstance(x, Num) else self.cp.constant(x)

    def __add__(self, b):
        return self._new(self.cp.fadd(self.slot, self._slot(b)))

    def __sub__(self, b):
        return self._new(self.cp.fsub(self.slot, self._slot(b)))

    def __mul__(self, b):
        return self._new(self.cp.fmul(self.slot, self._slot(b)))

    def __truediv__(self, b):
        return self._new(self.cp.fdiv(self.slot, self._slot(b)))

    def __rtruediv__(self, a):
        return self._new(self.cp.fdiv(self._slot(a), self.slot))

    def __neg__(self):
        return self._new(self.cp.neg(self.slot))


def function(name):
    return lambda z: z._new(z.cp.function(name, z.slot))


exp, ln, log10, sqrt = map(function, ["exp", "ln", "log10", "sqrt"])
sin, cos, tan = map(function, ["sin", "cos", "tan"])
sinh, cosh, tanh = map(function, ["sinh", "cosh", "tanh"])
coth, sech, csch = map(function, ["coth", "sech", "csch"])
cot, sec, csc = map(function, ["cot", "sec", "csc"])
atan, atanh = map(function, ["arctan", "arctanh"])


def sq(z):
    return z * z


# (identity, (min, max) of the real part, (min, max) of the imaginary part, both sides). The ranges keep
# away from poles, branch cuts and cancellation, where a small error of a function becomes a large one.
IDENTITIES = [
    ("sin(z)^2 + cos(z)^2 = 1", (-1e3, 1e3), (-1, 1), lambda z: (sq(sin(z)) + sq(cos(z)), z * 0.0 + 1.0)),
    # beyond 2^30 the kernels call the C library's functions
    ("sin(z)^2 + cos(z)^2 = 1, large z", (-4e9, 4e9), (-1, 1), lambda z: (sq(sin(z)) + sq(cos(z)), z * 0.0 + 1.0)),
    ("sin(2z) = 2 sin(z) cos(z)", (-50, 50), (-1, 1), lambda z: (sin(z * 2.0), sin(z) * cos(z) * 2.0)),
    ("cos(2z) = cos(z)^2 - sin(z)^2", (-50, 50), (-1, 1), lambda z: (cos(z * 2.0), sq(cos(z)) - sq(sin(z)))),
    ("tan(z) cos(z) = sin(z)", (-1.4, 1.4), (-1, 1), lambda z: (tan(z) * cos(z), sin(z))),
    ("tan(z) cot(z) = 1", (0.1, 1.4), (-20, 20), lambda z: (tan(z) * cot(z), z * 0.0 + 1.0)),
    ("sec(z) cos(z) = 1", (-1.4, 1.4), (-700, 700), lambda z: (sec(z) * cos(z), z * 0.0 + 1.0)),
    ("csc(z) sin(z) = 1", (0.1, 3), (-700, 700), lambda z: (csc(z) * sin(z), z * 0.0 + 1.0)),
    ("sec(z)^2 - tan(z)^2 = 1", (-1, 1), (-1, 1), lambda z: (sq(sec(z)) - sq(tan(z)), z * 0.0 + 1.0)),
    ("csc(z)^2 - cot(z)^2 = 1", (0.5, 2.5), (-1, 1), lambda z: (sq(csc(z)) - sq(cot(z)), z * 0.0 + 1.0)),
    ("cot(z) = csc(2z) + cot(2z)", (0.1, 1.4), (-1, 1), lambda z: (cot(z), csc(z * 2.0) + cot(z * 2.0))),
    ("ln(exp(z)) = z", (-700, 700), (-3, 3), lambda z: (ln(exp(z)), z)),
    ("exp(ln(z)) = z", (1e-3, 1e3), (-1e3, 1e3), lambda z: (exp(ln(z)), z)),
    ("exp(z) exp(-z) = 1", (-700, 700), (-10, 10), lambda z: (exp(z) * exp(-z), z * 0.0 + 1.0)),
    ("exp(z)^2 = exp(2z)", (-5, 5), (-10, 10), lambda z: (sq(exp(z)), exp(z * 2.0))),
    ("ln(z^2) = 2 ln(z)", (0.1, 1e3), (-0.09, 0.09), lambda z: (ln(sq(z)), ln(z) * 2.0)),
    ("ln(z) next to 1", (0.99, 1.01), (-0.01, 0.01), lambda z: (ln(z), -ln(1.0 / z))),
    ("log10(z) ln(10) = ln(z)", (1e-3, 1e3), (-1e3, 1e3), lambda z: (log10(z) * float(np.log(10)), ln(z))),
    ("cosh(z)^2 - sinh(z)^2 = 1", (-1, 1), (-10, 10), lambda z: (sq(cosh(z)) - sq(sinh(z)), z * 0.0 + 1.0)),
    ("cosh(z) + sinh(z) = exp(z)", (-0.5, 5), (-10, 10), lambda z: (cosh(z) + sinh(z), exp(z))),
    ("tanh(z) cosh(z) = sinh(z)", (-5, 5), (-1.4, 1.4), lambda z: (tanh(z) * cosh(z), sinh(z))),
    ("tanh(z) coth(z) = 1", (0.1, 30), (-1.4, 1.4), lambda z: (tanh(z) * coth(z), z * 0.0 + 1.0)),
    ("sech(z) cosh(z) = 1", (-700, 700), (-1.4, 1.4), lambda z: (sech(z) * cosh(z), z * 0.0 + 1.0)),
    ("csch(z) sinh(z) = 1", (1e-3, 700), (-1.4, 1.4), lambda z: (csch(z) * sinh(z), z * 0.0 + 1.0)),
    ("tanh(z)^2 + sech(z)^2 = 1", (-30, 30), (-1, 1), lambda z: (sq(tanh(z)) + sq(sech(z)), z * 0.0 + 1.0)),
    ("coth(z)^2 - csch(z)^2 = 1", (0.5, 30), (-1.4, 1.4), lambda z: (sq(coth(z)) - sq(csch(z)), z * 0.0 + 1.0)),
    # the inverse functions
    ("atan(tan(z)) = z", (-1.4, 1.4), (-2, 2), lambda z: (atan(tan(z)), z)),
    ("tan(atan(z)) = z", (0.1, 20), (-0.9, 0.9), lambda z: (tan(atan(z)), z)),
    ("atan(z) + atan(1/z) = pi/2", (0.01, 100), (-0.9, 0.9),
     lambda z: (atan(z) + atan(1.0 / z), z * 0.0 + np.pi / 2)),
    ("atanh(tanh(z)) = z", (-2, 2), (-1.4, 1.4), lambda z: (atanh(tanh(z)), z)),
    ("atanh(z) = ln((1 + z) / (1 - z)) / 2", (-0.9, 0.9), (-0.9, 0.9),
     lambda z: (atanh(z), ln((z + 1.0) / (-z + 1.0)) * 0.5)),
    ("sinh(ln(z + sqrt(z^2 + 1))) = z", (0, 10), (-0.9, 0.9), lambda z: (sinh(ln(z + sqrt(sq(z) + 1.0))), z)),
    ("cosh(ln(z + sqrt(z^2 - 1))) = z", (1.1, 10), (-0.9, 0.9), lambda z: (cosh(ln(z + sqrt(sq(z) - 1.0))), z)),
    ("tanh(ln((1 + z) / (1 - z)) / 2) = z", (-0.9, 0.9), (-0.9, 0.9),
     lambda z: (tanh(ln((z + 1.0) / (-z + 1.0)) * 0.5), z)),
]


def times_i(z):
    return z * 1j


# with an imaginary argument: complex programs only
COMPLEX_IDENTITIES = [
    ("exp(iz) = cos(z) + i sin(z)", (-50, 50), (-1, 1), lambda z: (exp(times_i(z)), cos(z) + times_i(sin(z)))),
    ("cosh(iz) = cos(z)", (-50, 50), (-3, 3), lambda z: (cosh(times_i(z)), cos(z))),
    ("cos(iz) = cosh(z)", (-3, 3), (-50, 50), lambda z: (cos(times_i(z)), cosh(z))),
    ("sinh(iz) = i sin(z)", (-50, 50), (-3, 3), lambda z: (sinh(times_i(z)), times_i(sin(z)))),
    ("sin(iz) = i sinh(z)", (-3, 3), (-50, 50), lambda z: (sin(times_i(z)), times_i(sinh(z)))),
    ("tanh(iz) = i tan(z)", (-1.4, 1.4), (-3, 3), lambda z: (tanh(times_i(z)), times_i(tan(z)))),
    ("coth(iz) tan(z) = -i", (0.1, 1.4), (-3, 3), lambda z: (coth(times_i(z)) * tan(z), z * 0.0 - 1j)),
    ("sech(iz) cos(z) = 1", (-1.4, 1.4), (-3, 3), lambda z: (sech(times_i(z)) * cos(z), z * 0.0 + 1.0)),
    ("csch(iz) sin(z) = -i", (0.1, 3), (-3, 3), lambda z: (csch(times_i(z)) * sin(z), z * 0.0 - 1j)),
    ("sech(iz) = sec(z)", (-1.4, 1.4), (-50, 50), lambda z: (sech(times_i(z)), sec(z))),
    ("cot(z) = i coth(iz)", (0.1, 3), (-50, 50), lambda z: (cot(z), times_i(coth(times_i(z))))),
    ("csc(z) = i csch(iz)", (0.1, 3), (-50, 50), lambda z: (csc(z), times_i(csch(times_i(z))))),
    ("atanh(iz) = i atan(z)", (0.1, 50), (-50, 50), lambda z: (atanh(times_i(z)), times_i(atan(z)))),
    ("ln(iz) = ln(z) + i pi/2", (0.1, 1e3), (-1e3, 0), lambda z: (ln(times_i(z)), ln(z) + 0.5j * np.pi)),
]


def identities(dtype):
    return IDENTITIES + (COMPLEX_IDENTITIES if dtype == "complex128" else [])


def program(dtype):
    """the arguments: a z for each identity; the outputs: the left side and the right side of each"""
    from symjit import Composer

    table = identities(dtype)
    cp = Composer(len(table), 2 * len(table))
    for i, (_, _, _, sides) in enumerate(table):
        for k, side in enumerate(sides(Num(cp, cp.arg(i)))):
            cp.assign(cp.out(2 * i + k), side.slot)
    return cp


def points(dtype, n, seed=SEED):
    """a matrix with n random points (rows) for each identity (columns)"""
    rng = np.random.default_rng(seed)
    table = identities(dtype)
    z = np.array([rng.uniform(*re, n) for _, re, _, _ in table]).T
    if dtype == "complex128":
        z = z + 1j * np.array([rng.uniform(*im, n) for _, _, im, _ in table]).T
        z[: n // 4] = z[: n // 4].real  # real numbers next to each other
        some = rng.random(z.shape) < 0.2  # and among complex ones
        some[: n // 4] = False
        z[some] = z[some].real
    return z


def evaluate(f, z):
    return f.evaluate_complex(z) if np.iscomplexobj(z) else f.evaluate(z)


def errors(f, z):
    """for each identity, the largest error at the points `z`, relative to 1 + |value|; inf for a NaN"""
    out = evaluate(f, z)
    left, right = out[:, 0::2], out[:, 1::2]
    with np.errstate(all="ignore"):
        e = np.abs(left - right) / (1 + np.abs(right))
    return np.where(np.isfinite(e), e, np.inf).max(axis=0)


def main():
    import util

    args = util.process_argv()

    from symjit import compile_composer

    dtype = args["dtype"]
    f = compile_composer(program(dtype), **args)
    z = points(dtype, 1003)
    matrix = errors(f, z)
    single = np.max([errors(f, z[i : i + 1]) for i in range(0, len(z), 10)], axis=0)

    for (name, *_), a, b in zip(identities(dtype), matrix, single):
        print(f"{name:36} matrix {a:.1e}   single points {b:.1e}")

    if max(matrix.max(), single.max()) <= TOLERANCE:
        print("<validation passed>")
    else:
        print("<validation failed>")


if __name__ == "__main__":
    main()
