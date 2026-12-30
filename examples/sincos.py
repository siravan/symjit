from symjit import compile_func, compile_composer, Composer
from sympy import *
import numpy as np

def sc(n=10):
    cp = Composer(1, 2)
    one = cp.constant(1.0)
    two = cp.constant(2.0)

    s = cp.fdiv(cp.arg(0), cp.constant(2**n))
    c = cp.fsub(one, cp.fdiv(cp.square(s), two))

    for i in range(n):
        s = cp.fmul(two, cp.fmul(s, c))
        c = cp.fsub(cp.fmul(two, cp.square(c)), one)

    cp.assign(cp.out(0), s)
    cp.assign(cp.out(1), c)
    return cp

cp = sc(10)

f = compile_composer(cp, dag=True)

print(f(0.5))
print(np.sin(0.5), np.cos(0.5))
