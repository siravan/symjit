import util

args = util.process_argv()

from sympy import symbols
from symjit import compile_func

X = symbols("x[0:100]")

b = True

for i in range(1, 100):
    f = compile_func(X[:i], sum(X[:i]), **args)
    y0 = f(*range(0, i))
    y1 = i * (i - 1) / 2
    b = b and y0 == y1

if b:
    print("<validation passed>")
else:
    print("<validation failed>")
