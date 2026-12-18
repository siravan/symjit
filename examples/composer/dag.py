import re
import numpy as np
import time
from statistics import mean

from random import randint, random
from symjit import Composer, compile_composer

import matplotlib.pyplot as plt

def generate(n, nrows):
    cp = Composer(n, 1)
    slots = [cp.arg(i) for i in range(n)]

    for _ in range(nrows):
        d = randint(0, n-1)
        l = slots[randint(0, n-1)]
        p = random()
        if p < 0.8:
            r = slots[randint(0, n-1)]
            if p < 0.4:
                slots[d] = cp.fadd(l, r)
            else:
                slots[d] = cp.fsub(l, r)
        else:
            if p < 0.85:
                slots[d] = cp.neg(l)
            elif p < 0.9:
                slots[d] = cp.abs(l)
            else:
                slots[d] = cp.mod(l, cp.constant(257))

    a = slots[0]
    for i in range(1, n):
        a = cp.fadd(a, slots[i])
    cp.assign(cp.out(0), a)
    return cp


N = 20
L = 25
b = True

k0 = []
k1 = []

for n in range(1, 35):
    tf = []
    tg = []
    kf = []
    kg = []

    for j in range(L):
        cp = generate(n, 1000)

        t0 = time.perf_counter_ns()
        f = compile_composer(cp)
        t1 = time.perf_counter_ns()
        tf.append((t1 - t0) * 1e-9)
        kf.append(len(re.findall(r"Stack\[\d+\] :=", f.dumps("bytecode"))))

        t0 = time.perf_counter_ns()
        g = compile_composer(cp, dag=True)
        t1 = time.perf_counter_ns()
        tg.append((t1 - t0) * 1e-9)
        kg.append(len(re.findall(r"Stack\[\d+\] :=", g.dumps("bytecode"))))

        x = np.random.randint(0, 256, size=(1, n))
        F = f.evaluate(x)
        G = g.evaluate(x)
        b = b and np.allclose(F, G)

    print(f"{n}:\t{mean(kf):.1f} -> {mean(kg):.1f}; {mean(tf):.3f} -> {mean(tg):.3f}")
    k0.append(mean(kf))
    k1.append(mean(kg))

fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1)
ax1.plot(k0, "o-")
ax2.plot(k1, "o-")
plt.show()


if b:
    print("<validation passed>")
else:
    print("<validation failed>")
