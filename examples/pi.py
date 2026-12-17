import util

args = util.process_argv()

import math

import numpy as np
from symjit import compile_func
from sympy import lambdify, symbols

# calculating pi using Machine formula

N = 21

def arctan_series(x):
    s = x

    for i in range(1, N):
        coef = -(1 + 2 * i) if (i & 1 == 1) else 1 + 2 * i
        s += x ** abs(coef) / coef

    return s


x, y = symbols("x y")
p = 4 * (4 * arctan_series(x) - arctan_series(y))
# print(p)

f = compile_func([x, y], p, **args)
g = lambdify([x, y], p)

F = f(1 / 5, 1 / 239)
G = g(1 / 5, 1 / 239)

print(F, "?=", G, "; pi = ", math.pi)
print(f.dumps("bytecode"))

if np.allclose(F, G):
    print("<validation passed>")
else:
    print("<validation failed>")
