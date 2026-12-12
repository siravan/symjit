"""Saved cardiac cell models: loads the .sjb and JSON files of three ION-B models and checks their
right-hand sides dy/dt on the models' validation points.

    python ionic.py                      # the float64 files
    python ionic.py --dtype=complex128   # the complex128 files (real inputs, the imaginary parts must be 0)

The models (from the ion project, written by make_models.py; see README.md):

    beeler_reuter_1977                     8 states    Hodgkin-Huxley gates
    tentusscher_noble_noble_panfilov_2004  17 states   gates and calcium handling
    ohara_rudy_cipa_v1_2017                48 states   Markov chains (IKr), CaMK

Each kernel takes the states, the time and the stimulus current I_stim, and returns dy/dt. The reference
values were computed by ion's own evaluator, independent of symjit; a value passes within the ION-B
tolerance: |got - ref| <= abs + rel * max(|ref|, scale).
"""
import argparse
import json
import os

import numpy as np

from symjit import load_func, load_json

MODELS = [
    "beeler_reuter_1977",
    "tentusscher_noble_noble_panfilov_2004",
    "ohara_rudy_cipa_v1_2017",
]

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def evaluate(f, args, dtype):
    if dtype == "complex128":
        return f.evaluate_complex(np.asarray(args, dtype=np.complex128))
    return f.evaluate(np.asarray(args, dtype=np.float64))


def check(name, dtype):
    with open(os.path.join(HERE, name + ".validation.json")) as fd:
        val = json.load(fd)
    args = np.array([p["args"] for p in val["points"]])
    ref = np.array([p["dydt"] for p in val["points"]])
    tol = val["tolerance"]
    lim = tol["abs"] + tol["rel"] * np.maximum(np.abs(ref), np.array(val["scale"]))

    suffix = ".complex" if dtype == "complex128" else ""
    ok = True
    for kind, load in (("sjb", load_func), ("json", load_json)):
        ext = ".sjb" if kind == "sjb" else ".json"
        f = load(os.path.join(HERE, name + suffix + ext))
        got = evaluate(f, args, dtype)
        assert got.shape == ref.shape, f"{name} ({kind}): shape {got.shape}, expected {ref.shape}"
        err = np.abs(got.real - ref)
        bad = ~(err <= lim)
        if dtype == "complex128":
            bad |= ~(got.imag == 0)
        worst = float(np.max(err / np.maximum(np.abs(ref), tol["abs"] / tol["rel"])))
        print(f"{name} ({kind}, {dtype}): {len(args)} points × {ref.shape[1]} states, "
              f"{int(bad.sum())} wrong, worst relative error {worst:.1e}")
        ok &= not bad.any()
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", default="float64", choices=["float64", "complex128"])
    dtype = parser.parse_args().dtype

    ok = True
    for name in MODELS:
        ok &= check(name, dtype)

    if ok:
        print("<validation passed>")
    else:
        print("<validation failed>")


if __name__ == "__main__":
    main()
