"""Writes `cases.json`, the reference values of the SymbAnaFis comparison cases, and copies the saved
programs (`*.sjb`, written by Symbolica with symjit 2.31.1).

The cases, their expressions and inputs come from a symjit-vs-SymbAnaFis benchmark package, which took
them from the SymbAnaFis v0.9.1 benchmarks (https://github.com/CokieMiner/SymbAnaFis, Apache 2.0):
numerical kernels, simplified expressions, initial states (the license: `SymbAnaFis-LICENSE`). Here: 67 rows per case (8 k + 3, so that
every SIMD kernel has a tail), spread over the package's inputs, and the outputs computed by mpmath
at 50 digits, rounded to f64.

    python make.py PACKAGE_DIR      (needs mpmath, numpy and sympy)
"""

import json
import os
import shutil
import sys

import mpmath as mp
import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import convert_xor, parse_expr, standard_transformations

ROWS = 67


def main(package):
    here = os.path.dirname(os.path.abspath(__file__))
    exprs = json.load(open(os.path.join(package, "expressions.json")))
    mp.mp.dps = 50
    cases = []
    for line in open(os.path.join(package, "cases.txt")):
        name, inputs, n_in, n_out = line.split()
        n_in, n_out = int(n_in), int(n_out)
        e = exprs[name]
        assert len(e["params"]) == n_in and len(e["exprs"]) == n_out, name
        data = np.fromfile(os.path.join(package, "inputs", inputs + ".bin"), "<f8").reshape(-1, n_in)
        rows = data[np.linspace(0, len(data) - 1, ROWS).astype(int)]
        params = sp.symbols(e["params"])
        local = dict(zip(e["params"], params))
        parsed = [parse_expr(s, local_dict=local, transformations=standard_transformations + (convert_xor,),
                             evaluate=False) for s in e["exprs"]]
        f = sp.lambdify(params, parsed, modules="mpmath")
        want = [[float(v) for v in f(*[mp.mpf(float(a)) for a in row])] for row in rows]
        cases.append(dict(name=name, params=e["params"], exprs=e["exprs"],
                          rows=rows.tolist(), want=want))
        shutil.copy(os.path.join(package, "programs", name + ".sjb"), here)
    with open(os.path.join(here, "cases.json"), "w") as out:
        out.write("[\n" + ",\n".join(json.dumps(c) for c in cases) + "\n]\n")


if __name__ == "__main__":
    main(sys.argv[1])
