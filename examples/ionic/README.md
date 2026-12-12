# Saved cardiac cell models

`ionic.py` loads three cardiac cell models saved as `.sjb` and as JSON (`symjit-application`) and checks
their right-hand sides dy/dt on each model's validation points. `legacy.sh` runs it real and complex:

```bash
python ionic.py                      # models/<name>.sjb and .json (float64)
python ionic.py --dtype=complex128   # models/<name>.complex.sjb and .complex.json
```

| Model | States | Structure |
|---|---|---|
| `beeler_reuter_1977` | 8 | Hodgkin–Huxley gates |
| `tentusscher_noble_noble_panfilov_2004` | 17 | gates and calcium handling |
| `ohara_rudy_cipa_v1_2017` | 48 | Markov chains (IKr), CaMK signalling |

The models are the ION-B files of the ion project (converted from the CellML Model Repository), compiled
through symjit's `Composer` by ion's `SymjitEvaluator`. A kernel takes the states, the time and the
stimulus current `I_stim`, and returns dy/dt in the order of the states. The reference values come from
ion's own evaluator, not from symjit; a value passes within the ION-B tolerance
`|got - ref| <= abs + rel * max(|ref|, scale)` (rel 1e-8, abs 1e-12).

`make_models.py ION_REPO` regenerates `models/` from an ion checkout. symjit has `expm1` for real numbers
only, so the complex files compute it as `exp(x) - 1`.
