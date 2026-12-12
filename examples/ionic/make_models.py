"""Writes the saved models of ionic.py from three ION-B cardiac cell models.

    python make_models.py ION_REPO

ION_REPO is a checkout of the ion project (its `ion` package and `models/ionb/cellml`). For each model
this writes, into models/:

    <name>.sjb, <name>.json                    the right-hand side dy/dt, real (float64)
    <name>.complex.sjb, <name>.complex.json    the same, complex (complex128)
    <name>.validation.json                     the validation points of the ION-B file

The kernel is ion's SymjitEvaluator: a Composer program whose arguments are the states, the time and the
stimulus current I_stim, and whose outputs are dy/dt in the order of the states. symjit has expm1 for real
numbers only, so the complex files compute expm1(x) as exp(x) - 1. The validation points
hold the arguments and the ION-B file's reference dy/dt (computed by ion's own evaluator), with the
file's tolerance and scales.
"""
import json
import os
import sys

MODELS = [
    "beeler_reuter_1977",                       # 8 states, 31 rows: Hodgkin-Huxley gates
    "tentusscher_noble_noble_panfilov_2004",    # 17 states, 110 rows: gates and calcium handling
    "ohara_rudy_cipa_v1_2017",                  # 48 states, 581 rows: Markov chains (IKr), CaMK
]


def complex_evaluator(B):
    """SymjitEvaluator whose Composer program computes expm1(x) as exp(x) - 1 (no complex expm1 in symjit)"""
    import numpy as np
    from ion.symjit_backend import Sym, SymjitEvaluator
    from symjit import Composer

    def expm1_by_exp(cp, x):
        return cp.fsub(cp.exp(x), cp.constant(1.0))

    Composer.expm1_by_exp = expm1_by_exp
    saved = Sym.UNARY[np.expm1]
    Sym.UNARY[np.expm1] = "expm1_by_exp"
    try:
        return SymjitEvaluator(B)
    finally:
        Sym.UNARY[np.expm1] = saved


def main(repo):
    sys.path.insert(0, repo)
    from ion.symjit_backend import SymjitEvaluator
    from symjit import compile_composer

    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "models")
    os.makedirs(out, exist_ok=True)

    for name in MODELS:
        with open(os.path.join(repo, "models", "ionb", "cellml", name + ".ionb.json")) as fd:
            B = json.load(fd)
        E = SymjitEvaluator(B)
        n, fails, worst = E.validate()
        assert fails == 0, f"{name}: {fails} of {n} validation points fail"
        f = E.f
        base = os.path.join(out, name)
        f.save(base + ".sjb", dtype="float64")
        f.dump(base + ".json", what="json", dtype="float64")
        g = compile_composer(complex_evaluator(B).composer, dtype="complex128")
        g.save(base + ".complex.sjb", dtype="complex128")
        g.dump(base + ".complex.json", what="json", dtype="complex128")

        val = B["validation"]
        points = []
        for p in val["points"]:
            y = [p["y"][s] for s in E.names]
            args = E.arguments(y, p["t"], p.get("inputs"))[0].tolist()
            points.append({"args": args, "dydt": [p["dydt"][s] for s in E.names]})
        with open(base + ".validation.json", "w") as fd:
            json.dump({
                "model": name,
                "args": E.args,
                "states": E.names,
                "tolerance": val.get("tolerance", {"rel": 1e-8, "abs": 1e-12}),
                "scale": [val.get("scale", {}).get(s, 0.0) for s in E.names],
                "points": points,
            }, fd, indent=1)
        print(f"{name}: {len(E.names)} states, {len(points)} points, worst relative error {worst:.1e}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
