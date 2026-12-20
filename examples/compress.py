import util

args = util.process_argv()

from symjit import compile_func
from sympy import sqrt, symbols


def p(x, y, z):
    return (x + y) * (x + x * z**2)

def q(x, y, z):
    return (x / y) * (x - z * y**2)


x, y, z = symbols("x y z")

f = compile_func([x, y, z], [p(x,y,z), q(x,z,y), p(y,x,z), q(y,z,x), p(z,x,y), q(z,y,x)], compress=True)
print(f.dumps("bytecode"))
print(f(2, 3, 4))

f = compile_func([x, y, z], [p(x,y,z), q(x,z,y), p(y,x,z), q(y,z,x), p(z,x,y), q(z,y,x)], compress=True, promote=True)
print(f.dumps("bytecode"))
print(f(2, 3, 4))
