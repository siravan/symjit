#!/usr/bin/env python3
"""The accuracy of the math library (`source.rs`) against mpmath, and the points of its test.

    python rust/libm/points.py [--count N] [--write] [function ...]

evaluates the reference implementation (the kernels have the same bits, which the tests check) at N
random arguments per range of each function, prints the largest error of each range in ulp, and with
`--write` puts the worst points of each range, and some others, in `points.txt`, which
`libm::tests::accuracy` reads. Needs mpmath and cargo."""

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


def error(job):
    """(error in ulp, the exact result as y + e ulp)"""
    name, x, got = job
    exact = EXACT[name](mpf(x))
    y = float(exact)
    return float(abs(mpf(got) - exact) / mpf(math.ulp(y))), y, float((exact - mpf(y)) / mpf(math.ulp(y)))


def evaluate(points):
    with tempfile.TemporaryDirectory() as d:
        file = Path(d) / "points.in"
        file.write_text("".join(f"{name} {bits(x)}\n" for name, x in points))
        subprocess.run(["cargo", "test", "--release", "--lib", "--quiet", "libm::tests::evaluate"],
                       cwd=HERE.parent.parent, env={**os.environ, "SYMJIT_LIBM_EVAL": str(file)},
                       check=True, stdout=subprocess.DEVNULL)
        lines = file.with_suffix(".out").read_text().split("\n")[:-1]
    assert len(lines) == len(points)
    return [double(line.split(" ")[2]) for line in lines]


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
            points += [(name, x) for x in xs]
    got = evaluate(points)
    jobs = [(name, x, y) for (name, x), y in zip(points, got)]
    with multiprocessing.Pool(args.jobs) as pool:
        errors = pool.map(error, jobs, chunksize=2000)

    lines = ["# name, x, and the result by mpmath as y + e ulp (bit patterns); by points.py\n"]
    for name, label, a, b in ranges:
        order = sorted(range(a, b), key=lambda i: -errors[i][0])
        w = order[0]
        over = sum(errors[i][0] > 1 for i in order) / len(order)
        print(f"{name:6} {label:14} {errors[w][0]:7.3f} ulp at {points[w][1]!r:26} {over:8.3%} above 1 ulp")
        rest = random.Random(name).sample(order[KEEP:], min(OTHERS, len(order) - KEEP))
        for i in dict.fromkeys(order[:KEEP] + rest):
            _, y, e = errors[i]
            lines.append(f"{name} {bits(points[i][1])} {bits(y)} {bits(e)}\n")
    if args.write:
        (HERE / "points.txt").write_text("".join(lines))


if __name__ == "__main__":
    main()
