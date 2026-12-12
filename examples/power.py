import util

args = util.process_argv()

import math
import numpy as np
from symjit import compile_func
from sympy import sin, symbols

# calculating pi using Machine formula

N = 150

x = symbols("x")

p = 0
q = 0
x0 = math.exp(math.log(N) / N)

for i in range(-N, N + 1):
    p += sin(1 + x**i) ** 2
    q += math.sin(1 + x0**i) ** 2

print(p)

f = compile_func([x], p, **args)

print("symjit:\t", f(x0))
print("evalf:\t", p.evalf(subs={x: x0}))
print("python:\t", q)

if np.allclose(f(x0), q):
    print("<validation passed>")
else:
    print("<validation failed>")
