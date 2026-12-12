import numpy as np
from symbolica import E, S
from symjit import compile_evaluator

ev = E("if(y, x + 1, x + 2)").evaluator([S("x"), S("y")])

X = np.random.rand(1000, 2)
X[:, 1] = X[:, 1] > 0.8

Y = ev.evaluate(X)
b = True

for simd_branch in [False, True]:
    print(f"simd_branch = {simd_branch}...")
    f_with_simd = compile_evaluator(ev, use_threads=False, simd_branch=simd_branch)
    Y_with_simd = f_with_simd.evaluate(X)
    b = b and np.allclose(Y_with_simd, Y)

if b:
    print("<validation passed>")
else:
    print("<validation failed>")
