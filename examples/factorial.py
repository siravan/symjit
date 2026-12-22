import util

args = util.process_argv()

import math
import numpy as np
from sympy import symbols, Piecewise
from symjit import compile_func


def factorial(x, n):
    if n == 0:
        return 1
    else:
        return Piecewise([n, x >= n], [1, True]) * factorial(x, n - 1)


x = symbols("x")

p = factorial(x, 20)
f = compile_func([x], p, **args)

# print(f.dumps("bytecode"))

print(f(18), " ?= ", math.factorial(18))

b = True
for i in range(20):
    b = b and np.allclose(f(i), math.factorial(i))

if b:
    print("<validation passed>")
else:
    print("<validation failed>")
