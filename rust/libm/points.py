#!/usr/bin/env python3
"""The accuracy of the math library (`source.rs`) against mpmath, and the points of its test.

    python rust/libm/points.py [--count N] [--write] [function ...]

evaluates the reference implementation (the kernels have the same bits, which the tests check) at N
random arguments per range of each function, prints the largest error of each range in ulp, and with
`--write` puts the worst points of each range, and some others, in `points.txt`, which
`libm::tests::accuracy` reads. The complex functions (`cplx_exp`, ...) have the error of the worse part of
the result, each in its own ulp, and `points_complex.txt`. Needs mpmath and cargo."""

import argparse
import math
import multiprocessing
import os
import random
import struct
import subprocess
import tempfile
from pathlib import Path

from mpmath import mp, mpf

HERE = Path(__file__).resolve().parent
TRIG_LIMIT = 2.0**30
KEEP, OTHERS = 12, 12  # points of each range in points.txt: the worst, and random ones

mp.prec = 240
EXACT = {
    "exp": mp.exp, "ln": mp.log, "log10": mp.log10, "sin": mp.sin, "cos": mp.cos,
    "sinh": mp.sinh, "cosh": mp.cosh, "tanh": mp.tanh, "coth": mp.coth, "sech": mp.sech,
    "csch": mp.csch,
}


def square(a, b):
    return a * a + b * b


# the parts of f(x + iy) from real functions, so that each has all its digits
S, C, SH, CH = mp.sin, mp.cos, mp.sinh, mp.cosh
COMPLEX = {
    "cplx_exp": lambda x, y: (mp.exp(x) * C(y), mp.exp(x) * S(y)),
    "cplx_sin": lambda x, y: (S(x) * CH(y), C(x) * SH(y)),
    "cplx_cos": lambda x, y: (C(x) * CH(y), -S(x) * SH(y)),
    "cplx_sinh": lambda x, y: (SH(x) * C(y), CH(x) * S(y)),
    "cplx_cosh": lambda x, y: (CH(x) * C(y), SH(x) * S(y)),
    "cplx_tanh": lambda x, y: (SH(x) * CH(x) / square(SH(x), C(y)), S(y) * C(y) / square(SH(x), C(y))),
    "cplx_coth": lambda x, y: (SH(x) * CH(x) / square(SH(x), S(y)), -S(y) * C(y) / square(SH(x), S(y))),
    "cplx_sech": lambda x, y: (CH(x) * C(y) / square(SH(x), C(y)), -SH(x) * S(y) / square(SH(x), C(y))),
    "cplx_csch": lambda x, y: (SH(x) * C(y) / square(SH(x), S(y)), -CH(x) * S(y) / square(SH(x), S(y))),
}


def ln_parts(x, y):
    """log |x + iy|, exact also next to |x + iy| = 1, and the angle"""
    a, b = max(abs(x), abs(y)), min(abs(x), abs(y))
    return mp.log(a) + mp.log1p((b / a) ** 2) / 2, mp.atan2(y, x)


COMPLEX["cplx_ln"] = ln_parts
COMPLEX["cplx_log10"] = lambda x, y: tuple(v / mp.log(10) for v in ln_parts(x, y))


def bits(x):
    return struct.pack(">d", x).hex()


def double(s):
    return struct.unpack(">d", bytes.fromhex(s))[0]


def uniform(a, b):
    return lambda r: r.uniform(a, b)


def log_uniform(a, b):
    """a random sign and 2^a <= |x| < 2^b"""
    return lambda r: math.ldexp(r.uniform(1, 2), r.randrange(a, b)) * r.choice([-1, 1])


def positive(f):
    return lambda r: abs(f(r))


def subnormal(r):
    return double("%016x" % r.randrange(1, 1 << 52))


def near_multiple(r):
    """a double next to a multiple of pi/2"""
    x = float(r.randrange(1, int(TRIG_LIMIT / 1.5708)) * mp.pi / 2)
    for _ in range(r.randrange(3)):
        x = math.nextafter(x, r.choice([0.0, math.inf]))
    return x * r.choice([-1, 1])


def closest_multiples():
    """the doubles below TRIG_LIMIT closest to multiples of pi/2, relative to their distance: the
    convergents of (pi/2) / 2^e and their multiples"""
    found = set()
    for e in range(-52, -22):
        # x = m 2^e near n pi/2: n / m near 2^e / (pi/2)
        a = mpf(2) ** e / (mp.pi / 2)
        h, k, h1, k1, y = 1, 0, 0, 1, a
        while True:
            q = int(mp.floor(y))
            h, k, h1, k1 = q * h + h1, q * k + k1, h, k
            if k >= 1 << 53:
                break
            for j in range(1, 6):
                if h > 0 and j * k < 1 << 53 and math.ldexp(j * k, e) < TRIG_LIMIT:
                    found.add(math.ldexp(j * k, e))
            if y == q:
                break
            y = 1 / (y - q)
    return sorted(found)


SMALL = log_uniform(-60, 0)
TRIG = [("|x| < pi/4", uniform(-0.7854, 0.7854)), ("|x| < 10", uniform(-10, 10)),
        ("|x| < 2^20", uniform(-(2.0**20), 2.0**20)), ("|x| < 2^30", uniform(-TRIG_LIMIT, TRIG_LIMIT)),
        ("near k pi/2", near_multiple), ("tiny", SMALL), ("closest", None)]
HYP = [("|x| < 1", uniform(-1, 1)), ("tiny", SMALL), ("1 to 3", lambda r: r.uniform(1, 3) * r.choice([-1, 1])),
       ("|x| < 40", uniform(-40, 40)), ("|x| < 710", uniform(-710, 710))]
SUB = [("708 to 746", lambda r: r.uniform(708, 746) * r.choice([-1, 1]))]
LOG = [("all", positive(log_uniform(-1022, 1024))), ("1/2 to 2", uniform(0.5, 2)),
       ("near 1", lambda r: 1 + log_uniform(-52, -4)(r)), ("subnormal", subnormal)]
RANGES = {
    "exp": [("|x| < 1", uniform(-1, 1)), ("|x| < 700", uniform(-700, 700)), ("tiny", SMALL),
            ("-745 to -708", uniform(-745.13, -708)), ("700 to 709.78", uniform(700, 709.78))],
    "ln": LOG, "log10": LOG + [("10^k", lambda r: 10.0 ** r.randrange(0, 23))],
    "sin": TRIG, "cos": TRIG, "sinh": HYP, "cosh": HYP, "tanh": HYP[:4], "coth": HYP[:4],
    "sech": HYP + SUB, "csch": HYP + SUB,
}


def both(a, b, swap=False):
    """a point with its parts from a and b"""
    return lambda r: (b(r), a(r))[:: 1 if swap else -1]


def near_circle(bits):
    """a point next to |x + iy| = 1, at a distance down to 2^-bits"""
    def sample(r):
        t, d = r.uniform(-math.pi, math.pi), log_uniform(-bits, -4)(r)
        return math.cos(t) * (1 + d), math.sin(t) * (1 + d)
    return sample


WIDE = log_uniform(-1074, 1023)
LN_RANGES = [
    ("both < 4", both(uniform(-4, 4), uniform(-4, 4))),
    ("near |z| = 1", near_circle(54)),
    ("near 1, i", lambda r: (r.choice([-1.0, 1.0]), log_uniform(-60, -1)(r))[:: r.choice([-1, 1])]),
    ("all", both(WIDE, WIDE)),
    ("same size", lambda r: (lambda e: (math.ldexp(r.uniform(-1, 1), e), math.ldexp(r.uniform(-1, 1), e)))(r.randrange(-1060, 1023))),
    ("tiny", both(log_uniform(-1074, -1000), log_uniform(-1074, -1000))),
    ("tiny angle", both(uniform(-40, 40), SMALL)),
]


def complex_ranges(name):
    """(label, sample) for (the part of the hyperbolic functions, the angle); sin and cos have them
    the other way around"""
    if name in ("cplx_ln", "cplx_log10"):
        return LN_RANGES
    top = 708 if name == "cplx_exp" else 710
    swap = name in ("cplx_sin", "cplx_cos")
    either = lambda a, b: lambda r: r.uniform(a, b) * r.choice([-1, 1])
    return [
        ("both < 4", both(uniform(-4, 4), uniform(-4, 4), swap)),
        ("tiny", both(SMALL, SMALL, swap)),
        ("very tiny", both(log_uniform(-1000, -400), log_uniform(-1000, -400), swap)),
        ("near a pole", both(log_uniform(-60, -2), near_multiple, swap)),
        ("20 to 24", both(either(20, 24), uniform(-10, 10), swap)),
        ("large", both(uniform(-top, top), uniform(-TRIG_LIMIT, TRIG_LIMIT), swap)),
        ("tiny angle", both(uniform(-40, 40), SMALL, swap)),
    ]


RANGES.update({name: complex_ranges(name) for name in COMPLEX})


def error_of(got, exact):
    """(error in ulp, the exact result as y + e ulp)"""
    y = float(exact)
    return float(abs(mpf(got) - exact) / mpf(math.ulp(y))), y, float((exact - mpf(y)) / mpf(math.ulp(y)))


def error(job):
    """(the error in ulp, then for each part of the result (y, e), the exact one being y + e ulp)"""
    name, x, got = job
    exact = COMPLEX[name](mpf(x[0]), mpf(x[1])) if name in COMPLEX else (EXACT[name](mpf(x[0])),)
    parts = [error_of(g, e) for g, e in zip(got, exact)]
    return max(p[0] for p in parts), [p[1:] for p in parts]


def evaluate(points):
    with tempfile.TemporaryDirectory() as d:
        file = Path(d) / "points.in"
        file.write_text("".join(f"{name} {' '.join(map(bits, x))}\n" for name, x in points))
        subprocess.run(["cargo", "test", "--release", "--lib", "--quiet", "libm::tests::evaluate"],
                       cwd=HERE.parent.parent, env={**os.environ, "SYMJIT_LIBM_EVAL": str(file)},
                       check=True, stdout=subprocess.DEVNULL)
        lines = file.with_suffix(".out").read_text().split("\n")[:-1]
    assert len(lines) == len(points)
    return [[double(v) for v in line.split(" ")[1 if name in COMPLEX else 2:]]
            for line, (name, _) in zip(lines, points)]


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--count", type=int, default=20000)
    args.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args.add_argument("--write", action="store_true")
    args.add_argument("functions", nargs="*")
    args = args.parse_args()
    points, ranges = [], []
    for name in args.functions or RANGES:
        for label, sample in RANGES[name]:
            r = random.Random(f"{name} {label}")
            xs = closest_multiples() if sample is None else [sample(r) for _ in range(args.count)]
            ranges.append((name, label, len(points), len(points) + len(xs)))
            points += [(name, x if name in COMPLEX else (x,)) for x in xs]
    got = evaluate(points)
    jobs = [(name, x, y) for (name, x), y in zip(points, got)]
    with multiprocessing.Pool(args.jobs) as pool:
        errors = pool.map(error, jobs, chunksize=2000)

    head = "# name, x, and the result by mpmath as y + e ulp (bit patterns); by points.py\n"
    head_complex = "# name, re, im, and for each part of the result y and e (y + e ulp; bit patterns); by points.py\n"
    lines, lines_complex = [head], [head_complex]
    for name, label, a, b in ranges:
        order = sorted(range(a, b), key=lambda i: -errors[i][0])
        w = order[0]
        over = sum(errors[i][0] > 1 for i in order) / len(order)
        x = points[w][1] if name in COMPLEX else points[w][1][0]
        print(f"{name:9} {label:14} {errors[w][0]:7.3f} ulp at {x!r:26} {over:8.3%} above 1 ulp")
        rest = random.Random(name).sample(order[KEEP:], min(OTHERS, len(order) - KEEP))
        for i in dict.fromkeys(order[:KEEP] + rest):
            values = [*points[i][1], *(v for part in errors[i][1] for v in part)]
            line = f"{name} {' '.join(map(bits, values))}\n"
            (lines_complex if name in COMPLEX else lines).append(line)
    if args.write:
        for file, text in [("points.txt", lines), ("points_complex.txt", lines_complex)]:
            if len(text) > 1:
                (HERE / file).write_text("".join(text))


if __name__ == "__main__":
    main()
