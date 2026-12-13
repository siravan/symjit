"""Unit tests for `symjit.disassemble` (symjit's own disassembler, the Rust library's cargo feature
`disasm`).

Run from the repository root with

    python -m unittest discover -s python/tests -v

A library built without the feature skips the tests that list machine code. Symbolica tests are
skipped without the `symbolica` package; reassembling a listing needs the binutils (Linux x86-64).
"""

import contextlib
import io
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.environ.get("SYMJIT_PYTHON_PATH", os.path.join(os.path.dirname(__file__), "..")))

from sympy import cos, sin, symbols

import symjit
from symjit import compile_func, disassemble, disassembly
from symjit import disasm

try:
    from symbolica import S, E

    HAS_SYMBOLICA = True
except ImportError:
    HAS_SYMBOLICA = False

HOST_X86 = platform.machine().lower() in ("x86_64", "amd64")
HOST_ARCH = "x86_64" if HOST_X86 else "aarch64" if platform.machine().lower() in ("aarch64", "arm64") else "riscv64"
# the host's kernels (RISC-V has no SIMD kernel)
HOST_KERNELS = ("scalar",) if HOST_ARCH == "riscv64" else ("scalar", "simd")

x, y = symbols("x y")

# `   offset:  hex  text`: x86-64 instructions as their bytes; AArch64 and RISC-V words and the data
# area's `.quad`s as their values (little-endian in memory)
ROW = re.compile(r"^\s*([0-9a-f]+):  ([0-9a-f]+)\s+(.*)$")


def compile_sample(**kwargs):
    return compile_func([x, y], [x * y + 3.5, sin(x)], **kwargs)


def _has_builtin():
    """whether this symjit has its disassembler (cargo feature `disasm`)"""
    try:
        disassembly(compile_sample())
        return True
    except ValueError:
        return False


HAS_DISASM = _has_builtin()
needs_disasm = unittest.skipUnless(HAS_DISASM, "symjit built without its disassembler (cargo feature `disasm`)")


def raw_kernel(f, kernel):
    """The bytes of a kernel, obtained independently from `disassemble`."""
    with tempfile.TemporaryDirectory() as d:
        return disasm._compiler_of(f).dump(os.path.join(d, "k.bin"), kernel)


def parse_listing(text, arch):
    """[(offset, bytes, text)] of a listing's rows (instructions and data words)"""
    rows = []
    for line in text.splitlines():
        m = ROW.match(line)
        if not m:
            continue
        hexed, what = m.group(2), m.group(3)
        if what.startswith(".quad"):
            raw = int(hexed, 16).to_bytes(8, "little")
        elif arch == "x86_64":
            raw = bytes.fromhex(hexed)
        else:
            raw = int(hexed, 16).to_bytes(len(hexed) // 2, "little")
        rows.append((int(m.group(1), 16), raw, what.split("//")[0].split("#")[0].strip()))
    return rows


def mnemonics(rows):
    return [text.split(" ")[0].lower() for _, _, text in rows if text and not text.startswith(".")]


class ListingChecks:
    """the listing covers the kernel: its rows, in order, are the kernel's bytes"""

    def check_listing(self, f, kernel, arch):
        text = disassembly(f, kernel)
        code = raw_kernel(f, kernel)
        first = text.splitlines()[0]
        self.assertIn(f"symjit {kernel} kernel, {arch}, {len(code)} bytes", first)
        rows = parse_listing(text, arch)
        offset = 0
        for pc, raw, _ in rows:
            self.assertEqual(pc, offset, f"{kernel}: a gap at {offset:#x}")
            offset += len(raw)
        self.assertEqual(b"".join(r for _, r, _ in rows), code)
        self.assertIn("\n@data:\n", text)
        self.assertNotIn(".word", text.split("@data:")[0])  # everything before the data area decodes
        return text, rows


class ArgumentTests(unittest.TestCase):
    def setUp(self):
        self.f = compile_sample()

    def test_exported(self):
        self.assertIs(symjit.disassemble, disassemble)
        self.assertIs(symjit.disassembly, disassembly)

    def test_rejects_other_objects(self):
        for bad in (42, "code", None, [1, 2], lambda z: z):
            with self.assertRaises(TypeError):
                disassemble(bad)

    def test_unknown_kernel(self):
        with self.assertRaisesRegex(ValueError, "kernel should be one of"):
            disassemble(self.f, "bogus")

    def test_no_tool_options(self):
        with self.assertRaises(TypeError):
            disassembly(self.f, tool="objdump")

    def test_function_without_code(self):
        with self.assertRaisesRegex(ValueError, "no compiled code"):
            disassemble(symjit.SymbolicaFunc(None))

    def test_bytecode_type_has_no_machine_code(self):
        f = compile_func([x], [x + 1], ty="bytecode")
        with self.assertRaisesRegex(ValueError, "does not generate machine code"):
            disassemble(f)

    def test_bytecode_kernel_is_text(self):
        text = disassembly(self.f, "bytecode")
        self.assertTrue(text.startswith("#! bytecode"))
        self.assertIn("call sin", text)

    def test_unavailable_kernel(self):
        # the RISC-V backend has no SIMD kernel
        f = compile_sample(ty="riscv")
        with self.assertRaisesRegex(ValueError, "`simd` kernel is not available"):
            disassemble(f, "simd")


@needs_disasm
class LoadedEvaluatorTests(ListingChecks, unittest.TestCase):
    """A saved Symbolica-bridge function loaded back (load_func): its compiler is the dtype's,
    for the complex one too (it was `f.compiler`, None: "the function has no compiled code")."""

    # out0 = p0 * p1 + p0, as compile_evaluator's instruction text (no symbolica package needed)
    EVALUATOR = str(([("mul", ("temp", 0), [("param", 0), ("param", 1)], 0),
                      ("add", ("out", 0), [("temp", 0), ("param", 0)], 0)], 1, []))

    def loaded(self, dtype):
        f = symjit.compile_evaluator(self.EVALUATOR, dtype=dtype, num_params=2, use_threads=False)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.sjb")
            f.save(path, dtype=dtype)
            return f, symjit.load_func(path)

    def test_compiler_is_the_dtypes(self):
        for dtype in ("float64", "complex128"):
            f, g = self.loaded(dtype)
            self.assertIsInstance(g, symjit.SymbolicaFunc)
            self.assertEqual(g.is_complex, dtype == "complex128")
            c = disasm._compiler_of(g)
            self.assertIs(c, g.complex_compiler if dtype == "complex128" else g.compiler)
            self.assertEqual(c.measure("ker-scalar-size"), disasm._compiler_of(f).measure("ker-scalar-size"))

    def test_loaded_complex_is_called_as_complex(self):
        _, g = self.loaded("complex128")
        a, b = 0.5 + 1j, 2.0 - 0.5j
        self.assertEqual(complex(g(a, b)[0, 0]), a * b + a)

    @unittest.skipUnless(HOST_X86, "needs an x86-64 host")
    def test_listing(self):
        for dtype in ("float64", "complex128"):
            f, g = self.loaded(dtype)
            _, rows = self.check_listing(g, "scalar", "x86_64")
            self.assertEqual(b"".join(r for _, r, _ in rows), raw_kernel(f, "scalar"))


@needs_disasm
class PrintingTests(unittest.TestCase):
    def setUp(self):
        self.f = compile_sample()

    def test_print_to_stdout(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            disassemble(self.f)
        self.assertEqual(out.getvalue(), disassembly(self.f) + "\n")

    def test_print_to_file(self):
        out = io.StringIO()
        disassemble(self.f, file=out)
        self.assertEqual(out.getvalue(), disassembly(self.f) + "\n")

    def test_returns_none(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(disassemble(self.f))

    def test_dumps_is_text(self):
        text = self.f.compiler.dumps("asm-scalar")
        self.assertIsInstance(text, str)
        self.assertIn("\t.globl symjit_scalar\n", text)


@needs_disasm
@unittest.skipUnless(HOST_X86, "needs an x86-64 host")
class X86Tests(ListingChecks, unittest.TestCase):
    def setUp(self):
        self.f = compile_sample()

    def test_scalar(self):
        text, rows = self.check_listing(self.f, "scalar", "x86_64")
        ms = mnemonics(rows)
        self.assertEqual(ms[0], "push")  # prologue
        self.assertIn("vmulsd", ms)  # x * y
        self.assertIn("vaddsd", ms)  # + 3.5
        self.assertEqual(sum(m == "call" for m in ms), 1)  # sin(x)

    def test_simd(self):
        _, rows = self.check_listing(self.f, "simd", "x86_64")
        self.assertTrue(any(m in ("vmulpd", "vmulsd") for m in mnemonics(rows)))

    def test_data_area(self):
        text, _ = self.check_listing(self.f, "scalar", "x86_64")
        data = text.split("\n@data:\n")[1]
        # the constant 3.5 and the address of `sin`, under their labels
        self.assertIn("_const_0_:", data)
        self.assertIn("# 3.5", data)
        self.assertIn("_func_sin_:", data)

    def test_complex_function(self):
        g = compile_func([x, y], [x * y + x, sin(y) * x], dtype="complex128")
        self.assertEqual(type(g).__name__, "FuncComplex")
        for kernel in ("scalar", "simd"):
            self.check_listing(g, kernel, "x86_64")

    def test_intermediate_options_change_code(self):
        small = compile_sample(opt_level=0)
        self.assertNotEqual(disassembly(small, "scalar"), disassembly(self.f, "scalar"))

    def test_more_functions(self):
        f = compile_func([x], [sin(x) * cos(x) + x**3])
        _, rows = self.check_listing(f, "scalar", "x86_64")
        self.assertEqual(sum(m == "call" for m in mnemonics(rows)), 2)  # sin and cos

    @unittest.skipUnless(
        platform.system() == "Linux" and all(shutil.which(t) for t in ("as", "ld", "objcopy")),
        "needs Linux x86-64 binutils",
    )
    def test_asm_assembles_to_the_kernel(self):
        for kernel in ("scalar", "simd"):
            text = disassembly(self.f, kernel, asm=True)
            self.assertIn(".intel_syntax noprefix", text)
            with tempfile.TemporaryDirectory() as d:
                with open(os.path.join(d, "k.s"), "w") as fd:
                    fd.write(text + "\n")
                for cmd in (
                    ["as", "-o", "k.o", "k.s"],
                    ["ld", "-Ttext=0", "-e", f"symjit_{kernel}", "-o", "k.elf", "k.o"],
                    ["objcopy", "-O", "binary", "-j", ".text", "k.elf", "k.out"],
                ):
                    subprocess.run(cmd, cwd=d, check=True, capture_output=True)
                with open(os.path.join(d, "k.out"), "rb") as fd:
                    self.assertEqual(fd.read(), raw_kernel(self.f, kernel), kernel)


@needs_disasm
class CrossArchitectureTests(ListingChecks, unittest.TestCase):
    """Code for each architecture can be generated (not run) and listed on any host."""

    def test_aarch64(self):
        f = compile_sample(ty="arm")
        for kernel in ("scalar", "simd"):
            text, rows = self.check_listing(f, kernel, "aarch64")
            code = [r for r in rows if not r[2].startswith(".quad")]
            self.assertTrue(all(len(r) == 4 for _, r, _ in code))  # fixed-width instructions
            ms = mnemonics(rows)
            self.assertIn("stp", ms)  # prologue
            self.assertTrue(any(m in ("fmadd", "fmul", "fmla") for m in ms))  # x * y + 3.5
            self.assertIn("blr", ms)  # call to sin

    def test_riscv64(self):
        f = compile_sample(ty="riscv")
        _, rows = self.check_listing(f, "scalar", "riscv64")
        ms = mnemonics(rows)
        self.assertIn("sd", ms)
        self.assertTrue(any(m.startswith("fmadd") or m.startswith("fmul") for m in ms))

    def test_x86_64(self):
        self.check_listing(compile_sample(ty="amd"), "scalar", "x86_64")

    def test_asm_form(self):
        for ty, arch in (("arm", "aarch64"), ("riscv", "riscv64"), ("amd", "x86_64")):
            text = disassembly(compile_sample(ty=ty), asm=True)
            self.assertIn(f"symjit scalar kernel, {arch}", text)
            self.assertIn("\t.globl symjit_scalar\n", text)


@needs_disasm
class F32Tests(unittest.TestCase):
    """the f32 twins of the kernels (no math calls: the downgrade refuses them)"""

    def test_scalar_f32(self):
        f = compile_func([x, y], [x * y + 3.5])
        text = disassembly(f, "scalar-f32", asm=True)
        self.assertIn(f"symjit scalar-f32 kernel, {HOST_ARCH}", text)
        self.assertIn("\nsymjit_scalar_f32:\n", text)
        self.assertIn(".quad 0x4060000040600000", text)  # 3.5 as a float in both halves

    def test_math_calls_are_refused(self):
        with self.assertRaises(ValueError):
            disassembly(compile_sample(), "scalar-f32")


@needs_disasm
class OptionTests(unittest.TestCase):
    """the options after `asm`: body, code/data, exact, comments, label prefixes"""

    def setUp(self):
        # no branches: its SIMD body does not leave for the epilogue
        self.f = compile_func([x, y], [x * y + 3.5, sin(x) * y])

    def test_body_is_part_of_the_kernel(self):
        for kernel in HOST_KERNELS:
            full = disassembly(self.f, kernel)
            body = disassembly(self.f, kernel, body=True, data=False)
            self.assertIn("\n@body:\n", body)
            rows = [l for l in body.splitlines() if ROW.match(l)]
            self.assertTrue(rows)
            self.assertTrue(all(r in full.splitlines() for r in rows))  # the same rows
            self.assertNotIn("ret", mnemonics(parse_listing(body, HOST_ARCH)))

    def test_asm_body_with_prefixes(self):
        text = disassembly(self.f, HOST_KERNELS[-1], asm=True, body=True, data=False, exact=False, comments=False,
                           code_prefix=".Lk3_", data_prefix=".Lkd0_")
        self.assertTrue(text.startswith(".Lk3_body:\n"), text)
        self.assertNotIn(".globl", text)
        self.assertNotIn("{", text)
        self.assertNotIn(".L_", text)

    def test_data_alone(self):
        text = disassembly(self.f, asm=True, code=False, comments=False, data_prefix=".Lkd0_")
        self.assertTrue(all(l.endswith(":") or l.startswith("\t.quad") for l in text.splitlines()), text)
        self.assertIn(".Lkd0_const_0_:", text)

    def test_bad_prefix(self):
        with self.assertRaisesRegex(ValueError, "code_prefix"):
            disassembly(self.f, asm=True, code_prefix="a;body")


@needs_disasm
@unittest.skipUnless(HAS_SYMBOLICA, "needs symbolica")
class SymbolicaTests(ListingChecks, unittest.TestCase):
    def setUp(self):
        a, b = S("a"), S("b")
        self.evaluator = E("a*b + a^2").evaluator([a, b])

    @unittest.skipUnless(HOST_X86, "needs an x86-64 host")
    def test_real_and_complex(self):
        for dtype in ("float64", "complex128"):
            f = symjit.compile_evaluator(self.evaluator, dtype=dtype)
            self.assertIsInstance(f, symjit.SymbolicaFunc)
            self.check_listing(f, "scalar", "x86_64")
            self.check_listing(f, "simd", "x86_64")


if __name__ == "__main__":
    unittest.main()
