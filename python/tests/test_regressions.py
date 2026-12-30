"""Regression tests for bugs found by fuzzing and review.

Each test compiles a minimal expression that used to give wrong results (or abort the
process) and compares it with numpy.
"""

import ctypes
import math
import mmap
import os
import platform
import sys
import unittest
import warnings

import numpy as np
import sympy as sp
from sympy import And, Max, Min, Or, Piecewise, Xor, Rational, cos, exp, log, sin, sqrt, symbols

sys.path.insert(0, os.environ.get("SYMJIT_PYTHON_PATH", os.path.join(os.path.dirname(__file__), "..")))

from symjit import Composer, compile_composer, compile_func

x, y, z = symbols("x y z")

R = np.random.default_rng(3)
XR = R.uniform(-2, 2, (3, 33))
XC = R.uniform(-1.5, 1.5, (3, 33)) + 1j * R.uniform(-1.5, 1.5, (3, 33))
# the last points lie in every quadrant of the complex plane (branch cuts)
ZC = np.array([0.5 + 0.3j, -1.2 + 0.4j, 2 + 0j, -2 + 0j, 0.1 - 0.9j, -0.5 - 0.5j, -0.3 - 2j, 1e-3 + 1j])


def reference(exprs, X):
    """See test_fuzz.reference: falls back to pointwise evaluation for an expression whose
    vectorized numpy code raises a ragged-array ValueError (some sympy/numpy version
    combinations, e.g. on macOS/arm64, hit this for expressions such as `Min(0, -z)`; not
    reproducible with the versions pinned here)."""
    n = X.shape[1]
    rows = []
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for e in exprs:
            fi = sp.lambdify([x, y, z], e, "numpy")
            try:
                rows.append(np.broadcast_to(np.asarray(fi(*X)), (n,)))
            except ValueError:
                rows.append(np.array([fi(*pt) for pt in X.T]))
        return np.array(rows)


OPTS = [dict(opt_level=0), dict(opt_level=1), dict(opt_level=2), dict(opt_level=3), dict(opt_level=2, compact=False)]


class Regressions(unittest.TestCase):
    def check(self, exprs, X, options=None, complex_=False, tol=1e-9):
        exprs = list(exprs)
        ref = reference(exprs, X)
        for o in options or OPTS:
            kw = dict(o)
            if complex_:
                kw["dtype"] = "complex128"
            f = compile_func([x, y, z], exprs, **kw)
            n = X.shape[1]
            vec = np.array(f(*X)).reshape(len(exprs), n)
            sc = np.array([np.ravel(f(*X[:, i])) for i in range(n)]).T
            for kind, got in (("vectorized", vec), ("scalar", sc)):
                with self.subTest(options=o, kind=kind, exprs=str(exprs)):
                    np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)

    def test_shared_call_result(self):
        # fuse_save3 dropped the stack save of a call result that was used again;
        # the compactor panicked ("cannot find Stack[48]") and aborted the process
        self.check([sin(y), sin(y) * x], XR)
        self.check([sin(y), sin(y) + cos(y) * sin(y)], XR)
        self.check([exp(x), exp(x) / (1 + y * y)], XR)
        self.check([sin(y), z, sin(y) * z], XR)
        self.check([sin(y), Piecewise((z, sin(y) < x), (x, True))], XR)

    def test_fma_load_minus_with_temp(self):
        # fuse_fma3 fused a Load+Minus while a Times operand lived in the Temp register
        self.check([-(z - y) ** 3 + log(1 + z * z)], XR)
        self.check([-(-(y**3) - y + z) ** 3 + log(Min(0, -z) ** 2 + 1)], XR)
        self.check([-(z - y) ** 3 + Min(0, -z)], XR)

    def test_complex_neg_of_temp(self):
        # neg/abs/sign used the Temp register as scratch, so a Temp operand became zero
        self.check([1.135 - y**3], XC, complex_=True)
        self.check([2.0 - y**2, x - y**3], XC, complex_=True)
        self.check([cos(1 / z)], XC, complex_=True)
        self.check([sin(1 / (z**2 + 1))], XC, complex_=True)
        self.check([cos(1 / z)], XC, complex_=True, options=[dict(opt_level=2, fast_complex=False)])

    def test_complex_fractional_power(self):
        # x**1.5 was rewritten as sqrt(x**3), which is the wrong branch for complex x
        Z = np.tile(ZC, 5)[:33]
        X = np.stack([Z, Z, Z])
        for e in (z ** Rational(3, 2), z ** Rational(5, 2), z ** Rational(-3, 2), z ** Rational(1, 3), sqrt(z)):
            self.check([e], X, complex_=True, options=[dict(opt_level=0), dict(opt_level=2), dict(opt_level=2, fast_complex=False)])

    def test_piecewise_many_branches(self):
        # Piecewise with three or more branches raised an AttributeError in structure.py
        self.check([Piecewise((1, x < 0), (2, x < 1), (3, True))], XR)
        self.check([Piecewise((x, x < y), (y, y < z), (z, True))], XR)
        self.check([Piecewise((sin(x), x < -1), (x * y, x < 0), (z, x < 1), (y - z, True))], XR)

    def test_nary_boolean(self):
        # sympy flattens nested And/Or/Xor into one operation with more than two operands, and
        # compilation failed with `missing poly op: and` / `missing poly op: or`
        a, b, c, d = x < y, y < z, z < 0.5, x < 0
        self.check([Piecewise((x, Or(a, b, c)), (z, True))], XR)
        self.check([Piecewise((x, And(a, b, c)), (z, True))], XR)
        self.check([Piecewise((x, Xor(a, b, c)), (z, True))], XR)
        self.check([Piecewise((x, Or(And(a, b, c), And(b, c, d), d)), (z, True))], XR)

    def test_piecewise_without_final_true(self):
        # a Piecewise whose last condition is not `True` is undefined (nan) outside its
        # conditions in sympy, but symjit treated the last branch as the else branch
        X = np.array([[-1.0, 0.5, 5.0]] * 3)
        self.check([Piecewise((1, x < 0), (2, x < 1))], X)
        self.check([Piecewise((x, x < 0))], X)

    def test_complex_sign(self):
        # sign(z) = z / |z|, and 0 at 0
        f = compile_func([x], [sp.sign(x)], dtype="complex128")
        zc = np.append(ZC, 0j)
        want = np.where(zc == 0, 0, zc / np.where(zc == 0, 1, np.abs(zc)))
        np.testing.assert_allclose(np.ravel(f(zc)), want, rtol=1e-14, atol=0)

    def test_composer_log10_and_log(self):
        # `Composer.log10` sent `log`, which the `Composer` reads as Symbolica's `log`, the natural
        # logarithm: log10(7.5) gave 2.0149 (ln 7.5). It sends `log10` now; `log` is natural
        cp = Composer(1, 3)
        x = cp.arg(0)
        cp.assign(cp.out(0), cp.log10(x))
        cp.assign(cp.out(1), cp.log(x))
        cp.assign(cp.out(2), cp.function("log", x))
        for dtype in ("float64", "complex128"):
            with self.subTest(dtype=dtype):
                got = compile_composer(cp, dtype=dtype)(7.5)[0]
                want = [math.log10(7.5), math.log(7.5), math.log(7.5)]
                for g, w in zip(got, want):
                    self.assertAlmostEqual(complex(g), w, delta=1e-15)

    def test_composer_complex_divide_by_constant(self):
        # x86 fast complex: a constant divisor is loaded into Reg::Temp, which `divide` used as
        # scratch, so z / 4 gave (0.5-0.5j) for z = 0.5 with the indirect translator (which
        # turns `fdiv`, z * recip(4), into a division; found by the Rust kernel builder)
        cp = Composer(1, 2)
        z = cp.arg(0)
        cp.assign(cp.out(0), cp.fdiv(z, cp.constant(4.0)))
        cp.assign(cp.out(1), cp.fdiv(z, cp.constant(4.0 + 1.0j)))
        for options in (dict(), dict(direct=False), dict(direct=False, fast_complex=False)):
            with self.subTest(options=options):
                f = compile_composer(cp, dtype="complex128", **options)
                for v in (0.5, 0.5 - 1.5j):
                    got = f.evaluate_complex([[v]])[0]
                    self.assertAlmostEqual(complex(got[0]), v / 4, delta=1e-15)
                    self.assertAlmostEqual(complex(got[1]), v / (4 + 1j), delta=1e-15)

    def test_composer_complex_recursion(self):
        # `Composer.call` marked every call `is_real`, so with the indirect translator a
        # recursive call took the real parts of its arguments: f(a, b) below, which recurses
        # once and returns b, gave 3 instead of 3+4j
        cp = Composer(2, 1)
        a, b = cp.arg(0), cp.arg(1)
        stop = cp.lt(cp.real(a), cp.constant(0.5))
        base, rec = cp.new_block(), cp.new_block()
        r = rec.call(None, rec.complex(cp.constant(0.0), cp.imag(a)), b)
        cp.append_if_else(stop, base, rec)
        cp.assign(cp.out(0), cp.join(stop, b, r))
        for options in (dict(), dict(direct=False), dict(direct=False, fast_complex=False)):
            with self.subTest(options=options):
                f = compile_composer(cp, dtype="complex128", **options)
                self.assertEqual(complex(f.evaluate_complex([[1 + 2j, 3 + 4j]])[0, 0]), 3 + 4j)

    def test_compressed_stack_slots_freed_after_calls(self):
        # The compactor never returned to the pool a stack slot whose last read was a call's
        # LoadArgs (it recorded the last use one instruction later than it checked). In
        # compressed programs, where shared values are passed to funclets, the frame grew with
        # the program: Symbolica's 3-loop evaluator needed 36954 slots instead of 15996, and its
        # SIMD kernel was refused for the stack limit. A call that passes the same slot twice
        # must free it once.
        from symjit import compile_evaluator

        def evaluator(n):
            ir, t = [], 0

            def dot(a, b, c, d, kind):
                nonlocal t
                ir.append(("mul", ("temp", t), [(kind, a), (kind, b)], 0))
                ir.append(("mul", ("temp", t + 1), [(kind, c), (kind, d)], 0))
                ir.append(("add", ("temp", t + 2), [("temp", t), ("temp", t + 1)], 0))
                t += 3
                return t - 1

            for k in range(n):
                s = [dot((k + j) % 8, (k + 2 * j + 1) % 8, (k + 3 * j + 2) % 8, (k + j + 5) % 8, "param")
                     for j in range(4)]
                # shared values passed to funclets; the last call repeats an argument
                for m, r in enumerate([dot(s[0], s[1], s[2], s[3], "temp"),
                                       dot(s[3], s[2], s[1], s[0], "temp"),
                                       dot(s[0], s[1], s[0], s[2], "temp")]):
                    ir.append(("add", ("out", 3 * k + m), [("temp", r), ("const", 0)], 0))
            return str((ir, t, [1]))

        rng = np.random.default_rng(7)
        X = rng.uniform(0.5, 1.5, (5, 8)) + 1j * rng.uniform(0.5, 1.5, (5, 8))
        ev = evaluator(100)
        sizes, values = [], []
        for options in (dict(compress=False), dict(compress=True), dict(compress=True, ultra=True)):
            f = compile_evaluator(ev, dtype="complex128", num_params=8, fast_complex=True,
                                  use_simd=False, use_threads=False, **options)
            sizes.append(f.complex_compiler.measure("stack-size"))
            values.append(f.evaluate_complex(X))
        # the compressed frames are about as large as the uncompressed one (1344 before)
        self.assertLess(max(sizes[1:]), sizes[0] + 16)
        for v in values[1:]:
            np.testing.assert_allclose(v, values[0], rtol=1e-14)

    def test_compressed_funclets_with_many_arguments(self):
        # Compression mode passes the first arguments of a funclet in registers, or (opt_level
        # 3, "ultra" entry) packs their stack slot numbers into general registers, 4 per
        # register. The real AVX-512 SIMD kernel asked for 32 such arguments, but there were 4
        # registers (16 arguments): a funclet with more than 16 arguments aborted the process
        # (index out of bounds), at any opt_level. There are now 8 registers on Unix (6 on
        # Windows). The results must equal the uncompressed ones.
        from symjit import compile_evaluator

        def funclets(n_terms, temps):
            # 4 outputs, each a sum of `n_terms` products of two parameters, or of temps that
            # copy the parameters (stack slots, the packed entry): one funclet with
            # 2 * n_terms arguments (real) or n_terms arguments (complex, split by trim)
            ir, t = [], 0
            if temps:
                ir = [("add", ("temp", i), [("param", i), ("const", 0)], 0) for i in range(64)]
                t = 64
            leaf = ("temp" if temps else "param", None)
            sums = []
            for k in range(4):
                prods = []
                for i in range(n_terms):
                    a, b = (2 * i + k) % 64, (2 * i + 3 * k + 1) % 64
                    ir.append(("mul", ("temp", t), [(leaf[0], a), (leaf[0], b)], 0))
                    prods.append(t)
                    t += 1
                ir.append(("add", ("temp", t), [("temp", j) for j in prods], 0))
                sums.append(t)
                t += 1
            ir += [("mul", ("out", k), [("const", 0), ("temp", s)], 0) for k, s in enumerate(sums)]
            return str((ir, t, [1]))

        rng = np.random.default_rng(5)
        X = rng.uniform(0.5, 1.5, (37, 64))
        cases = [(n, temps, dt) for n in [8, 12, 16, 20] for temps in [False, True] for dt in ["float64", "complex128"]]
        cases += [(n, True, "complex128") for n in [24, 30, 40]]
        for n_terms, temps, dtype in cases:
            ev = funclets(n_terms, temps)
            base = dict(dtype=dtype, num_params=64, use_threads=False)
            if dtype == "complex128":
                base["fast_complex"] = True
                args = X + 0.5j * X[::-1]
            else:
                args = X

            def run(**kw):
                f = compile_evaluator(ev, **base, **kw)
                if dtype == "complex128":
                    return np.vstack([f.evaluate_complex(args[:1]), f.evaluate_complex(args)])
                return np.vstack([f.evaluate(args[:1]), f.evaluate(args)])

            want = run(compress=False, use_simd=False)
            for level in [2, 3]:
                for simd, simd512 in [(False, False), (True, False), (True, True)]:
                    with self.subTest(n_terms=n_terms, temps=temps, dtype=dtype, level=level, simd=simd, simd512=simd512):
                        got = run(compress=True, opt_level=level, use_simd=simd, enable_simd512=simd512)
                        np.testing.assert_allclose(got, want, rtol=1e-13)

    def test_real_kernel_times_imaginary_unit(self):
        # The builder rewrote `x * i` (and `x * -i`) as `times_i(x)` in real kernels too, where
        # the native generators emit nothing for it: the result was whatever the register held
        # (often `x`, or a leftover value), so real Symbolica evaluators with imaginary
        # constants were wrong, more so in compression mode (GL297: 1e3 to 1e63 relative
        # error). A real kernel holds the real part of `i * x`, which is 0.
        from symjit import Composer, compile_composer, compile_evaluator

        rng = np.random.default_rng(9)
        X = rng.uniform(0.5, 1.5, (37, 8))
        # constants: 0: 1, 1: i, 2: -i
        ir = [
            ("mul", ("temp", 0), [("param", 0), ("const", 1)], 0),  # x0 * i -> 0
            ("mul", ("temp", 1), [("const", 2), ("param", 1)], 0),  # -i * x1 -> 0
            ("add", ("temp", 2), [("param", 2), ("temp", 0)], 0),  # x2
            ("mul", ("temp", 3), [("temp", 2), ("param", 3), ("const", 1)], 0),  # 0
            ("add", ("out", 0), [("temp", 1), ("param", 4)], 0),  # x4
            ("add", ("out", 1), [("temp", 2), ("temp", 3), ("const", 0)], 0),  # x2 + 1
        ]
        # the same shape 4 times with different parameters: a funclet in compression mode
        for k in range(4):
            ir.append(("mul", ("temp", 4 + k), [("param", k), ("param", k + 4), ("param", (k + 1) % 8), ("const", 1)], 0))
        ir.append(("add", ("out", 2), [("temp", 4 + k) for k in range(4)] + [("param", 5)], 0))  # x5
        ev = f"({ir}, 8, [1, 1𝑖, -1𝑖])"
        want = np.stack([X[:, 4], X[:, 2] + 1, X[:, 5]], axis=1)
        for kw in [dict(compress=False), dict(compress=False, opt_level=0), dict(compress=True, opt_level=2),
                   dict(compress=True, opt_level=3), dict(use_simd=False), dict(enable_simd512=True)]:
            with self.subTest(**kw):
                f = compile_evaluator(ev, dtype="float64", num_params=8, use_threads=False, **kw)
                np.testing.assert_array_equal(np.vstack([f.evaluate(X[:1]), f.evaluate(X)]), np.vstack([want[:1], want]))

        # the indirect translator of the Composer (`direct=False`) goes through the same builder
        cp = Composer(2, 2)
        cp.assign(cp.out(0), cp.fadd(cp.fmul(cp.arg(0), cp.constant(1j)), cp.arg(1)))
        cp.assign(cp.out(1), cp.fadd(cp.fmul(cp.constant(-1j), cp.arg(0)), cp.arg(1)))
        for direct in [True, False]:
            with self.subTest(direct=direct):
                f = compile_composer(cp, direct=direct, use_threads=False)
                np.testing.assert_array_equal(f.evaluate(X[:, :2]), np.stack([X[:, 1], X[:, 1]], axis=1))

    def test_complex_tanh_near_poles(self):
        # The complex tanh (code.rs `tanh_c`, also behind coth, tan and cot) divided sinh 2x by
        # cosh 2x + cos 2y, which cancels near the poles z = i (k + 1/2) pi: up to 1e8 ulp
        # there, and hundreds of ulp for |x|, |y| < 3. It now divides by sinh^2 x + cos^2 y.
        try:
            import mpmath as mp
        except ImportError:
            self.skipTest("needs mpmath")

        x = sp.Symbol("x")
        rng = np.random.default_rng(4)
        n = 400
        z = np.concatenate([rng.uniform(-1e-3, 1e-3, n)
                            + 1j * (np.pi / 2 * (2 * rng.integers(-10, 10, n) + 1) + rng.uniform(-1e-3, 1e-3, n)),
                            rng.uniform(-3, 3, n) + 1j * rng.uniform(-3, 3, n)])
        for name in ["tanh", "coth", "tan", "cot"]:
            zz = z if name in ("tanh", "coth") else z.imag + 1j * z.real  # tan's poles are real
            got = np.ravel(compile_func([x], [getattr(sp, name)(x)], dtype="complex128")(zz))
            worst = 0.0
            with mp.workprec(200):
                for a, c in zip(got, zz):
                    r = getattr(mp, name)(mp.mpc(c.real, c.imag))
                    e = max(abs(mp.mpf(a.real) - r.real), abs(mp.mpf(a.imag) - r.imag)) / np.spacing(float(abs(r)))
                    worst = max(worst, float(e))
            self.assertLess(worst, 8, name)

    @unittest.skipUnless(
        sys.platform == "linux" and platform.machine() in ("x86_64", "aarch64"), "needs Linux on x86-64 or aarch64"
    )
    def test_complex_kernel_real_callbacks_dirty_upper_half(self):
        # A real user function returns a double: the ABIs define only d0/xmm0[63:0], and the fast
        # complex kernels took the imaginary part from the register's upper half, which is what the
        # callee left there. ctypes callbacks clear it with most libffi builds, but not on GitHub's
        # Linux aarch64 runners. The callbacks here are a bare `ret` (they return their first
        # argument and leave the upper half as the caller passed it), in executable memory.
        code = bytes.fromhex("c3") if platform.machine() == "x86_64" else bytes.fromhex("c0035fd6")
        try:
            buf = mmap.mmap(-1, mmap.PAGESIZE, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
        except (OSError, ValueError, AttributeError) as e:  # e.g. W^X policies
            self.skipTest(f"no executable memory: {e}")
        buf.write(code)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        keep1 = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)(addr)
        keep2 = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double, ctypes.c_double)(addr)
        f1, f2 = sp.Function("f1"), sp.Function("f2")
        defuns = {f1: keep1, f2: keep2}
        zs = [0.5 + 0.25j, -2 + 0.75j, 3 - 1j]
        ws = [4.0 + 8j, 0.5 - 1j, -1 + 0.5j]
        for options in (dict(), dict(fast_complex=False), dict(use_simd=False)):
            with self.subTest(options=options):
                f = compile_func([x, y], [f1(x) + y, f2(x, y) * x], dtype="complex128", defuns=defuns, **options)
                for a, b in zip(zs, ws):
                    got = np.ravel(f(a, b))
                    np.testing.assert_array_equal(got, [a.real + b, a.real * a])
                # the matrix interface (the SIMD kernel)
                got = np.asarray(f(np.array(zs), np.array(ws)))
                np.testing.assert_array_equal(got, [[a.real + b for a, b in zip(zs, ws)], [a.real * a for a in zs]])
        del keep1, keep2, f  # before the memory goes

    def test_complex_kernel_real_callbacks(self):
        # In complex kernels without fast complex (`complexify`), a user function (a real
        # callback) got the imaginary part of its first argument as its second argument, and
        # its result kept a stale imaginary part.
        f1, f2 = sp.Function("f1"), sp.Function("f2")
        defuns = {f1: lambda a: 2 * a + 1, f2: lambda a, b: a - 3 * b}
        zs = [0.5 + 1j, -2 + 0.25j, 3 - 1j, 1.5 + 0.5j]
        ws = [1.0 + 2j, 0.5 - 1j, -1 + 0j, 2 + 3j]
        for options in (dict(fast_complex=False), dict(fast_complex=False, use_simd=False), dict()):
            with self.subTest(options=options):
                f = compile_func([x, y], [f1(x) + y, f2(x, y) * x], dtype="complex128", defuns=defuns, **options)
                for a, b in zip(zs, ws):
                    got = np.ravel(f(a, b))
                    np.testing.assert_allclose(got, [2 * a.real + 1 + b, (a.real - 3 * b.real) * a], rtol=1e-15)

    def test_disassembly_of_ty_with_options(self):
        # `ty` may carry options ("native;key=value;..."), which `disasm` did not strip
        from symjit.disasm import disassembly

        f = compile_func([x], [sp.sin(x) + x], ty="native;use_simd=false")
        try:
            text = disassembly(f, "scalar")
        except RuntimeError as e:  # no disassembler for this machine
            self.skipTest(str(e))
        self.assertTrue(len(text) > 0)

    def test_vectorized_ode_models_are_rejected(self):
        # the vectorized (indirect) kernels have no room for an ODE model's derivatives, which
        # overwrote the registers the kernel had saved on the stack (segfault); now an error
        import symjit

        path = os.path.join(os.path.dirname(__file__), "..", "..", "examples", "cellml", "beeler.json")
        with open(path) as fd:
            f = symjit.compile_json(fd.read())
        c = f.compiler
        buf = np.zeros((max(c.count_states, c.count_obs), 5))
        buf[1:9] = np.array(f.get_u0())[:, None]
        with self.assertRaisesRegex(ValueError, "vectorized calls of ODE models"):
            c.execute_vectorized(buf)
        # the scalar call still works
        d = f(0.0, f.get_u0(), *f.get_p())
        self.assertEqual(len(d), 8)
        self.assertTrue(np.all(np.isfinite(d)))


    # Issue #47 (fixed): the indirect translator (`direct=False`, compile_evaluator's default) did not trim
    # the `_call_` operand pair of a two-argument call (`powf`) or a branch condition: a long sum
    # there was refused ("the expression is too large (not enough scratch registers)"), and a call in
    # a condition ("unary operator ... is not recognized"). Complex mode on x86-64 has 5 scratch
    # registers: a balanced sum of 16-20 inputs needs 5, of 32 inputs 6. The direct translator has
    # no such trees. The programs are the issue's, in Symbolica's instruction form (constants are
    # rationals: integers or a/b).
    @staticmethod
    def _issue47_programs():
        p = lambda k: ("param", k)
        powf = ([("add", ("out", 0), [p(k) for k in range(20)], 0),
                 ("add", ("temp", 1), [p(k) for k in range(20, 40)], 0),
                 ("powf", ("out", 0), ("out", 0), ("temp", 1), False)], 3, [])
        # Symbolica's if/else: the branches write temporaries, merged by a `join`. `if_else` branches
        # on a slot read nowhere else (the `join` reads the same condition from another slot), so
        # that its condition is the tree itself.
        branch = ([("add", ("temp", 0), [p(k) for k in range(32)] + [("const", 1)], 0),
                   ("add", ("temp", 5), [p(k) for k in range(32)] + [("const", 1)], 0),
                   ("if_else", ("temp", 0), 1),
                   ("add", ("temp", 1), [p(32), ("const", 0)], 0),
                   ("goto", 2),
                   ("label", 1),
                   ("add", ("temp", 2), [p(33), ("const", 0)], 0),
                   ("label", 2),
                   ("join", ("out", 0), ("temp", 5), ("temp", 1), ("temp", 2))], 6, [0, -32])
        call = ([("fun", ("temp", 0), "exp", [], [p(0)], False),
                 ("add", ("temp", 1), [("temp", 0), ("const", 1)], 0),
                 ("fun", ("temp", 2), "exp", [], [p(0)], False),
                 ("add", ("temp", 3), [("temp", 2), ("const", 1)], 0),
                 ("if_else", ("temp", 1), 1),
                 ("add", ("temp", 4), [p(1), ("const", 0)], 0),
                 ("goto", 2),
                 ("label", 1),
                 ("add", ("temp", 5), [p(0), ("const", 0)], 0),
                 ("label", 2),
                 ("join", ("out", 0), ("temp", 3), ("temp", 4), ("temp", 5))], 6, [0, -1])

        rng = np.random.default_rng(47)
        Z = rng.uniform(0.05, 0.1, (5, 40)) + 0.01j * rng.uniform(-1, 1, (5, 40))
        B = rng.uniform(-1, 1, (5, 34)) + 1j * rng.uniform(-1, 1, (5, 34))
        B[:3, :32] = 1  # the condition is 0 (the else part) in the first three rows
        C = np.array([[0.5 + 0j, 0.25 - 1j], [0j, 0.25 - 1j]])
        return [
            ("powf", powf, Z, (np.sum(Z[:, :20], axis=1) ** np.sum(Z[:, 20:], axis=1))[:, None]),
            ("branch", branch, B, np.where(np.sum(B[:, :32], axis=1) - 32 != 0, B[:, 32], B[:, 33])[:, None]),
            ("call in a condition", call, C, np.where(np.exp(C[:, 0]) - 1 != 0, C[:, 1], C[:, 0])[:, None]),
        ]

    def _issue47(self, direct):
        from symjit import compile_evaluator
        for name, program, args, want in self._issue47_programs():
            for options in (dict(), dict(opt_level=0), dict(fast_complex=False)):
                with self.subTest(name, **options):
                    f = compile_evaluator(str(program), dtype="complex128", num_params=args.shape[1],
                                          use_threads=False, direct=direct, **options)
                    np.testing.assert_allclose(f.evaluate_complex(args), want, rtol=1e-12)

    def test_issue47_trees_direct(self):
        self._issue47(direct=True)

    def test_issue47_trees_indirect(self):
        self._issue47(direct=False)


    def test_indirect_translator_refuses_writes_in_both_branches(self):
        # The indirect translator (direct=False) converts the program to SSA form and merges the
        # values of an if/else only by a join. docs/COMPOSER.md's first `min` writes out(0) in
        # both branches without one: it compiled with direct=False and returned an unwritten
        # value (e.g. 6.95e-310) on the then path. It is now refused; the direct translator (the
        # Composer's default) computes it, and the join form compiles with both.
        from symjit import Composer, compile_composer

        def minimum(with_join):
            cp = Composer(2, 1)
            label_else, label_done = cp.new_label(), cp.new_label()
            cond = cp.lt(cp.arg(0), cp.arg(1))
            cp.branch_else(cond, label_else)
            if with_join:
                t1, t2 = cp.new_temp(), cp.new_temp()
                cp.assign(t1, cp.arg(0))
                cp.branch_if(cond, label_done)
                cp.set_label(label_else)
                cp.assign(t2, cp.arg(1))
                cp.set_label(label_done)
                cp.assign(cp.out(0), cp.join(cond, t1, t2))
            else:
                cp.assign(cp.out(0), cp.arg(0))
                cp.branch(label_done)
                cp.set_label(label_else)
                cp.assign(cp.out(0), cp.arg(1))
                cp.set_label(label_done)
            return cp

        with self.assertRaisesRegex(ValueError, "last written in a branch"):
            compile_composer(minimum(False), direct=False, use_threads=False)
        for with_join, direct in [(False, True), (True, True), (True, False)]:
            with self.subTest(with_join=with_join, direct=direct):
                f = compile_composer(minimum(with_join), direct=direct, use_threads=False)
                self.assertEqual(f(3, 5)[0], 3)
                self.assertEqual(f(5, 3)[0], 3)

    def test_composer_constants_of_any_magnitude(self):
        # Composer wrote a constant as its exact fraction, which the parser read in i128: outside
        # about 1e-20 .. 1e38 it wrapped around (1e-28 became inf, 3e38 a wrong number), and NaN or
        # ±inf raised a ValueError. Such constants are now written as floats.
        from symjit import Composer, compile_composer

        vals = [1e-6, 1e-28, 1.24e-28, 1e-300, 5e-324, 3e38, 1e300, -2.5e-200, 1 / 3, 10**50, -7,
                float("inf"), -float("inf"), float("nan")]
        cp = Composer(1, len(vals))
        for i, v in enumerate(vals):
            cp.assign(cp.out(i), cp.fadd(cp.arg(0), cp.constant(v)))
        got = compile_composer(cp, use_threads=False).evaluate(np.array([[0.0]]))[0]
        np.testing.assert_array_equal(got, np.array(vals, dtype=float))


    def test_bytecode_evaluators_compute(self):
        # 2.29.5: Symbolica evaluators and Composer programs with ty="bytecode" returned zeros
        # (the bridge ran machine code only); they run the interpreter now
        from symjit import Composer, compile_composer

        cp = Composer(2, 2)
        x, y = cp.arg(0), cp.arg(1)
        cp.assign(cp.out(0), cp.fadd(cp.function("sin", x), cp.fmul(x, cp.powi(y, 2))))
        cp.assign(cp.out(1), cp.fdiv(cp.constant(1.5), cp.fsub(x, y)))
        args = np.array([[0.5, 2.0], [1.5, -1.0], [-3.0, 0.25]])
        native = compile_composer(cp, use_threads=False).evaluate(args)
        bytecode = compile_composer(cp, ty="bytecode").evaluate(args)
        np.testing.assert_array_equal(bytecode, native)
        np.testing.assert_allclose(native[:, 0], np.sin(args[:, 0]) + args[:, 0] * args[:, 1] ** 2)

    def test_real_arg(self):
        # 2.29.5: the real arg was always 0
        x = symbols("x", real=True)
        f = compile_func([x], [sp.arg(x)])
        got = [f(v)[0] if np.ndim(f(v)) else f(v) for v in (-2.0, 2.0, 0.0)]
        np.testing.assert_array_equal(np.ravel(got), [math.pi, 0.0, 0.0])


class LargeArguments(unittest.TestCase):
    """2.25.3: complex tanh and coth were NaN from |re z| = 356 on, sech and csch 0 (|cosh z|^2 overflows), and
    all of them NaN at 1000; with the axes swapped, tan, cot, sec and csc. The library's functions (`recip` in
    code.rs) and the inlined ones; the kernels' limit between them is 710"""

    SIZES = [21.9, 22.1, 354.0, 355.0, 356.0, 400.0, 700.0, 708.0, 709.9, 710.0, 712.0, 746.0, 1000.0, 1e5, 1e300]
    OTHERS = [0.0, 0.5, -1.3, 3.0]
    OPTIONS = [dict(), dict(fast_complex=False), dict(stable_math=True), dict(inline_math=True), dict(inline_math_all=True),
               dict(inline_math=True, stable_math=True), dict(inline_math=True, enable_simd512=True)]

    @staticmethod
    def exact(z):
        """tanh, coth, sech, csch of z = x + iy with |x| > 20 (e^-2|x| < 1e-17), without overflow"""
        a, y, sign = np.abs(z.real), z.imag, np.sign(z.real)
        small = 4 * np.sin(y) * np.cos(y) * np.exp(-2 * a)
        g = 2 * np.exp(-a)
        re, im = g * np.cos(y), -g * np.sin(y)
        return [sign + 1j * small, sign - 1j * small, re + 1j * sign * im, sign * re + 1j * im]

    def close(self, got, want, message):
        for g, w in ((got.real, want.real), (got.imag, want.imag)):
            # (subnormal results may be 0: the library's cosh overflows at 710.5)
            np.testing.assert_allclose(g, w, rtol=2e-13, atol=1e-307, err_msg=message)

    def test_reciprocal_functions(self):
        x = sp.Symbol("x")
        z = np.array([complex(s * a, b) for a in self.SIZES for s in (1, -1) for b in self.OTHERS])
        hyperbolic = self.exact(z)
        names = ["tanh", "coth", "sech", "csch"]
        # f(x + iy) for tan ... from the hyperbolic one of y + ix
        swap = lambda v: v.imag + 1j * v.real  # noqa: E731
        tan, cot = swap(hyperbolic[0]), -swap(hyperbolic[1])
        sec, csc = np.conj(hyperbolic[2]), -swap(hyperbolic[3])
        for kw in self.OPTIONS:
            f = compile_func([x], [getattr(sp, n)(x) for n in names], dtype="complex128", **kw)
            g = compile_func([x], [sp.tan(x), sp.cot(x), sp.sec(x), sp.csc(x)], dtype="complex128", **kw)
            for h, arg, want in ((f, z, hyperbolic), (g, z.imag + 1j * z.real, [tan, cot, sec, csc])):
                with self.subTest(**kw):
                    self.close(np.array(h(arg)), np.array(want), "array")
                    points = np.array([h(a) for a in arg]).T
                    self.close(points, np.array(want), "single points")


class ComposerInputs(unittest.TestCase):
    """A function of a `Composer` called with arrays (`f([1, 2])`) wrote a row for each of their
    elements to an output of one row, up to 2.32.0: heap corruption."""

    KINDS = [dict(), dict(use_simd=False), dict(ty="bytecode"), dict(dtype="complex128")]

    def functions(self):
        for kw in self.KINDS:
            c = Composer(2, 3)
            c.assign(c.out(0), c.fadd(c.arg(0), c.arg(1)))
            c.assign(c.out(1), c.fmul(c.arg(0), c.arg(1)))
            c.assign(c.out(2), c.arg(1))
            f = compile_composer(c, **kw)
            yield kw, f, f.evaluate_complex if f.is_complex else f.evaluate

    def test_calls(self):
        for kw, f, _ in self.functions():
            with self.subTest(**kw):
                for args in ((3, 4), (3.0, 4.0), (np.float64(3), np.int32(4)), ([3], [4]), (np.array([3.0]), np.array([4.0]))):
                    np.testing.assert_array_equal(f(*args), [[7, 12, 4]])
                for args in (([1, 2], [3, 4]), (np.ones(1000), np.ones(1000)), (np.ones((2, 2)), 1.0), ([], [])):
                    with self.assertRaisesRegex(ValueError, "the arguments are numbers"):
                        f(*args)
                for args in ((), (1.0,), (1.0, 2.0, 3.0)):
                    with self.assertRaisesRegex(ValueError, r"shape \(num_samples, 2\)"):
                        f(*args)

    def test_matrices(self):
        for kw, _, evaluate in self.functions():
            with self.subTest(**kw):
                v = np.arange(34.0).reshape(17, 2)
                want = np.array([v[:, 0] + v[:, 1], v[:, 0] * v[:, 1], v[:, 1]]).T
                np.testing.assert_array_equal(evaluate(v), want)
                np.testing.assert_array_equal(evaluate(v.tolist()), want)
                self.assertEqual(evaluate(np.ones((0, 2))).shape, (0, 3))
                for shape in ((), (2,), (17, 1), (17, 3), (2, 17), (3, 2, 500), (17, 2, 1)):
                    with self.assertRaisesRegex(ValueError, r"shape \(num_samples, 2\)"):
                        evaluate(np.ones(shape))

    def test_library_checks_the_output(self):
        for kw, f, _ in self.functions():
            with self.subTest(**kw):
                c, k = (f.complex_compiler, 2) if f.is_complex else (f.compiler, 1)
                dtype = np.complex128 if f.is_complex else np.float64
                outs = np.full((4, 3), 5, dtype=dtype)
                with self.assertRaises(ValueError):
                    c.evaluate_matrix(np.ones((5, 2), dtype=dtype), outs, k)
                np.testing.assert_array_equal(outs, 5)
                c.evaluate_matrix(np.ones((4, 2), dtype=dtype), outs, k)
                np.testing.assert_array_equal(outs, [[2, 1, 1]] * 4)


if __name__ == "__main__":
    unittest.main()
