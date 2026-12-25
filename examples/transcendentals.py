import util
import os

args = util.process_argv()

import numpy as np
from symjit import *
from sympy import *


HERE = os.path.dirname(os.path.abspath(__file__))
N = 11

funcs = [
    ("sin.json", lambda x: np.sin(x)),
    ("cos.json", lambda x: np.cos(x)),
    ("tan.json", lambda x: np.tan(x)),
    ("csc.json", lambda x: 1 / np.sin(x)),
    ("sec.json", lambda x: 1 / np.cos(x)),
    ("cot.json", lambda x: 1 / np.tan(x)),
    ("arctan.json", lambda x: np.arctan(x)),
    ("arctanh.json", lambda x: np.arctanh(x)),
    ("sinh.json", lambda x: np.sinh(x)),
    ("cosh.json", lambda x: np.cosh(x)),
    ("tanh.json", lambda x: np.tanh(x)),
    ("csch.json", lambda x: 1 / np.sinh(x)),
    ("sech.json", lambda x: 1 / np.cosh(x)),
    ("coth.json", lambda x: 1 / np.tanh(x)),
    ("exp.json", lambda x: np.exp(x)),
    ("ln.json", lambda x: np.log(x)),
    ("log10.json", lambda x: np.log10(x)),
]

funcs_cplx = [
    ("cplx_sin.json", lambda x: np.sin(x)),
    ("cplx_cos.json", lambda x: np.cos(x)),
    ("cplx_tan.json", lambda x: np.tan(x)),
    ("cplx_csc.json", lambda x: 1 / np.sin(x)),
    ("cplx_sec.json", lambda x: 1 / np.cos(x)),
    ("cplx_cot.json", lambda x: 1 / np.tan(x)),
    ("cplx_arctan.json", lambda x: np.arctan(x)),
    ("cplx_arctanh.json", lambda x: np.arctanh(x)),
    ("cplx_sinh.json", lambda x: np.sinh(x)),
    ("cplx_cosh.json", lambda x: np.cosh(x)),
    ("cplx_tanh.json", lambda x: np.tanh(x)),
    ("cplx_csch.json", lambda x: 1 / np.sinh(x)),
    ("cplx_sech.json", lambda x: 1 / np.cosh(x)),
    ("cplx_coth.json", lambda x: 1 / np.tanh(x)),
    ("cplx_exp.json", lambda x: np.exp(x)),
    ("cplx_ln.json", lambda x: np.log(x)),
    ("cplx_log10.json", lambda x: np.log10(x)),
]


funcs_cplx_re = [
    ("cplx_sin_re.json", lambda x: np.sin(np.real(x))),
    ("cplx_cos_re.json", lambda x: np.cos(np.real(x))),
    ("cplx_tan_re.json", lambda x: np.tan(np.real(x))),
    ("cplx_csc_re.json", lambda x: 1 / np.sin(np.real(x))),
    ("cplx_sec_re.json", lambda x: 1 / np.cos(np.real(x))),
    ("cplx_cot_re.json", lambda x: 1 / np.tan(np.real(x))),
    ("cplx_arctan_re.json", lambda x: np.arctan(np.real(x))),
    ("cplx_arctanh_re.json", lambda x: np.arctanh(np.real(x))),
    ("cplx_sinh_re.json", lambda x: np.sinh(np.real(x))),
    ("cplx_cosh_re.json", lambda x: np.cosh(np.real(x))),
    ("cplx_tanh_re.json", lambda x: np.tanh(np.real(x))),
    ("cplx_csch_re.json", lambda x: 1 / np.sinh(np.real(x))),
    ("cplx_sech_re.json", lambda x: 1 / np.cosh(np.real(x))),
    ("cplx_coth_re.json", lambda x: 1 / np.tanh(np.real(x))),
    ("cplx_exp_re.json", lambda x: np.exp(np.real(x))),
    ("cplx_ln_re.json", lambda x: np.log(np.real(x))),
    ("cplx_log10_re.json", lambda x: np.log10(np.real(x))),
]

def test_func(func):
    f = load_json(os.path.join(HERE, "../rust/libm/", func[0]))

    X = np.random.rand(1, N)
    Y = func[1](X)
    Z = f(X)

    if np.allclose(Y, Z):
        return true
    else:
        for (x, y, z) in zip(X, Y, Z):
            print(x, y, z)
        return false


def test_func_cplx(func):
    f = load_json(os.path.join(HERE, "../rust/libm/", func[0]))

    re = np.random.rand(1, N)
    im = np.random.rand(1, N)

    X = re + im*1j
    Y = func[1](X)
    Z = f(re, im)

    if np.allclose(Y.real, Z[0]) and np.allclose(Y.imag, Z[1]):
        return true
    else:
        for i in range(N):
            print(X[0][i], Y[0][i], Z[0][0][i] + Z[1][0][i]*1j)
        return false


def test_func_cplx_re(func):
    f = load_json(os.path.join(HERE, "../rust/libm/", func[0]))

    re = np.random.rand(1, N)
    im = np.zeros((1, N))
    X = re + im*1j
    Y = func[1](X)
    Z = f(re, im)

    if np.allclose(Y.real, Z[0]):
        return true
    else:
        for i in range(N):
            print(X[0][i], Y[0][i], Z[0][0][i])
        return false


bb = True

if args["dtype"] == "float64":
    for func in funcs_cplx:
        b = test_func_cplx(func)
        print(f"{func[0]} => {b}")
        bb = bb and b
    for func in funcs_cplx_re:
        b = test_func_cplx_re(func)
        print(f"{func[0]} => {b}")
        bb = bb and b
else:
    for func in funcs:
        b = test_func(func)
        print(f"{func[0]} => {b}")
        bb = bb and b

if bb:
    print("<validation passed>")
else:
    print("<validation failed>")
