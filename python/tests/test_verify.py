"""Unit tests for `symjit.verify` and the `verify` option (the register verifier, in the Rust
library's cargo feature `disasm`).

Run from the repository root with

    python -m unittest discover -s python/tests -v

A library built without the feature skips the tests. `SYMJIT_VERIFY=1` turns the verifier on for
every compilation, to check a whole test suite.
"""

import os
import platform
import re
import unittest
import warnings

from sympy import Piecewise, exp, sin, symbols

import symjit
from symjit import VerificationError, compile_func, verify

x, y = symbols("x y")
HEADER = re.compile(r"^# verify (scalar|simd|fast) kernel, (x86_64|aarch64|riscv64): "
                    r"(\d+) instructions, (\d+) errors, (\d+) warnings"
                    r"( \(no clobber check: compiled without `verify`\))?$")


def sample(**kwargs):
    # arithmetic, a call and a branch
    return compile_func([x, y], [x * y + sin(x), Piecewise((exp(y), x > y), (x + y, True))], **kwargs)


def _has_verifier():
    try:
        verify(compile_func([x], [x + 1.0]))
        return True
    except ValueError:
        return False


HAS_VERIFIER = _has_verifier()


def headers(report):
    # (kernel, arch, instructions, errors, warnings): without the clobber-check note
    return [HEADER.match(line).groups()[:5] for line in report.split("\n") if line.startswith("# verify")]


class ArgumentTests(unittest.TestCase):
    def test_exported(self):
        self.assertIn("verify", symjit.__all__ if hasattr(symjit, "__all__") else dir(symjit))
        self.assertTrue(issubclass(VerificationError, ValueError))

    def test_rejects_other_objects(self):
        with self.assertRaises(TypeError):
            verify(42)

    def test_bytecode_type_has_no_machine_code(self):
        with self.assertRaises(ValueError):
            verify(sample(ty="bytecode"))

    @unittest.skipUnless(HAS_VERIFIER, "symjit built without its disassembler (cargo feature `disasm`)")
    def test_unknown_kernel(self):
        with self.assertRaises(ValueError):
            verify(sample(), "vector")


@unittest.skipUnless(HAS_VERIFIER, "symjit built without its disassembler (cargo feature `disasm`)")
class ReportTests(unittest.TestCase):
    def test_every_target(self):
        # code for each architecture is made (and verified) on any host
        arch = {"amd": "x86_64", "arm": "aarch64", "riscv": "riscv64"}
        for ty in ("amd", "arm", "riscv"):
            with self.subTest(ty=ty):
                report = verify(sample(ty=ty))
                found = headers(report)
                self.assertTrue(found)
                for kernel, a, count, errors, _ in found:
                    if ty != "amd":
                        self.assertEqual(a, arch[ty])
                    self.assertGreater(int(count), 10)
                    self.assertEqual(errors, "0")
                self.assertEqual(found[0][0], "scalar")

    def test_sse(self):
        # the SSE generator (`amd-sse`, or `amd` on an x86-64 CPU without AVX): its `ifelse` reads
        # 16 bytes from an 8-byte scratch slot with `andnpd`, upper half unused
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = sample(ty="amd-sse")
        for _, a, _, errors, _ in headers(verify(f)):
            self.assertEqual((a, errors), ("x86_64", "0"))

    def test_complex(self):
        for fast_complex in (True, False):
            with self.subTest(fast_complex=fast_complex):
                f = compile_func([x, y], [exp(x) * y - sin(x) / y], dtype="complex128",
                                 fast_complex=fast_complex)
                for _, _, _, errors, _ in headers(verify(f)):
                    self.assertEqual(errors, "0")

    def test_one_kernel(self):
        found = headers(verify(sample(), "scalar"))
        self.assertEqual([h[0] for h in found], ["scalar"])
        # RISC-V has only the scalar kernel
        both = ["scalar"] if platform.machine().lower() == "riscv64" else ["scalar", "simd"]
        found = headers(verify(sample(), both))
        self.assertEqual([h[0] for h in found], both)

    def test_missing_kernel(self):
        # no fast kernel: two inputs, two outputs
        with self.assertRaises(ValueError):
            verify(sample(), "fast")
        # skipped when not asked for
        self.assertNotIn("fast", [h[0] for h in headers(verify(sample()))])

    def test_fast_kernel(self):
        f = compile_func([x, y], [x * y + sin(x)])
        found = headers(verify(f, "fast"))
        self.assertEqual(found[0][0], "fast")
        self.assertEqual(found[0][3], "0")

    def test_clobber_check(self):
        # only a function compiled with `verify` has the labels the clobber check needs
        # (SYMJIT_VERIFY=1 turns it on for every compilation)
        if not os.environ.get("SYMJIT_VERIFY"):
            self.assertIn("(no clobber check", verify(sample()))
        self.assertNotIn("(no clobber check", verify(sample(verify=True)))

    def test_warnings(self):
        # an ARM complex call moves the result into d0 (fmov d0, d0), then loads it from the
        # stack: a dead store
        f = compile_func([x], [sin(x) + x], ty="arm", dtype="complex128")
        report = verify(f, "scalar")
        self.assertIn("\nwarning ", report)
        self.assertIn("dead store", report)
        quiet = verify(f, "scalar", warnings=False)
        self.assertNotIn("warning ", quiet)
        self.assertEqual(headers(quiet), headers(report))


def constant_notes(report):
    # the constant tracking's notes: (message without the MIR instruction, ...)
    return [re.sub(r" \(MIR instruction \d+\)", "", line.split(": ", 1)[1].split("    #")[0])
            for line in report.split("\n") if line.startswith("note ")]


@unittest.skipUnless(HAS_VERIFIER, "symjit built without its disassembler (cargo feature `disasm`)")
class ConstantTests(unittest.TestCase):
    """constant tracking: notes on the operations whose inputs are all constants"""

    @staticmethod
    def composer():
        # sqrt(2) * 3 and sin(0.5): constants computed in the kernel; x * sqrt(2): not
        c = symjit.Composer(1, 2)
        x0 = c.arg(0)
        r2 = c.sqrt(c.constant(2.0))
        t = c.fmul(r2, c.constant(3.0))
        s = c.function("sin", c.constant(0.5))
        c.assign(c.out(0), c.fadd(c.fmul(t, x0), s))
        c.assign(c.out(1), c.fmul(c.fmul(x0, r2), x0))
        return c

    def test_found(self):
        for ty in ("amd", "arm", "riscv"):
            with self.subTest(ty=ty):
                f = symjit.compile_composer(self.composer(), ty=ty, verify=True)
                report = verify(f, "scalar")
                self.assertIn("# constants: 3 operations on constants (3 MIR instructions)", report)
                self.assertEqual(constant_notes(report), [
                    "computes a constant from constants",
                    "computes a constant from constants",
                    "calls sin with constant arguments",
                ])
                # notes are neither errors nor warnings
                self.assertEqual(headers(report)[0][3:], ("0", "0"))

    def test_parameters_are_not_constants(self):
        # a parameter is read-only but not a constant (Symbolica passes its inputs as parameters)
        a = symbols("a")
        f = compile_func([x], [x * a + 1.0], params=[a], ty="riscv")
        self.assertEqual(constant_notes(verify(f)), [])

    def test_folded_input(self):
        # SymPy's numbers are folded before symjit sees them
        f = compile_func([x], [x * 3.5 + sin(x) * 2 ** 0.5 + 2.25])
        self.assertNotIn("# constants", verify(f))

    def test_loop_counter(self):
        # a loop counter starts as a constant, but its value differs from one iteration to the
        # next: not a constant
        from sympy import Sum
        k = symbols("k")
        for ty in ("amd", "arm", "riscv"):
            with self.subTest(ty=ty):
                f = compile_func([x], [Sum(x ** k / (k + 1), (k, 0, 20))], ty=ty)
                self.assertEqual(constant_notes(verify(f, "scalar")), [])

    def test_quiet(self):
        f = symjit.compile_composer(self.composer())
        quiet = verify(f, "scalar", warnings=False)
        self.assertNotIn("note ", quiet)
        self.assertNotIn("# constants", quiet)


@unittest.skipUnless(HAS_VERIFIER, "symjit built without its disassembler (cargo feature `disasm`)")
class OptionTests(unittest.TestCase):
    def test_compile_with_verify(self):
        for kwargs in ({}, {"promote": True}, {"dag": True}, {"ty": "arm"}, {"ty": "riscv"},
                       {"opt_level": 3}, {"use_simd": False}):
            with self.subTest(**kwargs):
                f = sample(verify=True, **kwargs)
                if kwargs.get("ty") is None:
                    self.assertAlmostEqual(f(0.5, 0.25)[0], 0.5 * 0.25 + 0.479425538604203)

    def test_other_entries(self):
        from symjit import compile_ode, compile_jac
        t = symbols("t")
        compile_ode(t, [x, y], [-y, x], verify=True)
        compile_jac(t, [x, y], [-y * x, sin(x) + y], verify=True)


if __name__ == "__main__":
    unittest.main()
