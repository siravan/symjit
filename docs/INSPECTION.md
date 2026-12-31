# Code Inspection

SymJit can show the machine code it generates, check it, and print or save the intermediate representation (MIR)
it is made from. No external tool (such as `objdump`) is needed.

## Listing the machine code

`symjit.disassemble(f)` prints the machine code of a compiled function. For example,

```python
from symjit import compile_func, disassemble
from sympy import symbols

x, y = symbols('x y')
f = compile_func([x, y], [x + y, x * y])
disassemble(f, body=True, data=False)
```

prints (on x86-64)

```
# symjit scalar kernel, x86_64, 320 bytes: code 0x0..0xf0, data 0xf0..0x140; body 0x74..0x9a
@body:
      74:  c4c17b105500      vmovsd xmm2, qword ptr [r13]
      7a:  c4c17b104508      vmovsd xmm0, qword ptr [r13+0x8]
      80:  c5eb58d8          vaddsd xmm3, xmm2, xmm0
      84:  c4c17b115d10      vmovsd qword ptr [r13+0x10], xmm3
      8a:  c4c17b104508      vmovsd xmm0, qword ptr [r13+0x8]
      90:  c5eb59e0          vmulsd xmm4, xmm2, xmm0
      94:  c4c17b116518      vmovsd qword ptr [r13+0x18], xmm4
@body_end:
@success:
```

`r13` points to the memory of the kernel: the inputs (`x` at `[r13]`, `y` at `[r13+0x8]`), followed by the outputs.
`body=True` lists only the code of the expressions and `data=False` leaves the constants out; a plain
`disassemble(f)` lists the whole kernel, with its prologue and epilogue and the data area.

The second argument selects the kernel. A function has up to three: `"scalar"` (the default: one point a call), `"simd"`
(for array inputs), and `"fast"` (see [Fast Functions](./OPTIMIZATION.md#fast-functions)). The SIMD kernel does the same on
four points at once:

```python
disassemble(f, "simd", body=True, data=False)
```

```
# symjit simd kernel, x86_64, 416 bytes: code 0x0..0x100, data 0x100..0x1a0; body 0x74..0x9a
@body:
      74:  c4c17d105500      vmovupd ymm2, ymmword ptr [r13]
      7a:  c4c17d104520      vmovupd ymm0, ymmword ptr [r13+0x20]
      80:  c5ed58d8          vaddpd ymm3, ymm2, ymm0
      84:  c4c17d115d40      vmovupd ymmword ptr [r13+0x40], ymm3
      8a:  c4c17d104520      vmovupd ymm0, ymmword ptr [r13+0x20]
      90:  c5ed59e0          vmulpd ymm4, ymm2, ymm0
      94:  c4c17d116560      vmovupd ymmword ptr [r13+0x60], ymm4
@body_end:
@success:
```

A function can be compiled for another architecture (`ty="arm"`, `"riscv"`, `"amd"`) to inspect its code on any host,
without running it:

```python
g = compile_func([x, y], [x + y, x * y], ty="arm")
disassemble(g, body=True, data=False)
```

```
// symjit scalar kernel, aarch64, 200 bytes: code 0x0..0xc8, data 0xc8..0xc8; body 0x64..0x7c
@body:
      64:  fd400262          ldr d2, [x19, #0]
      68:  fd400663          ldr d3, [x19, #8]
      6c:  1e632844          fadd d4, d2, d3
      70:  fd000a64          str d4, [x19, #16]
      74:  1e630845          fmul d5, d2, d3
      78:  fd000e65          str d5, [x19, #24]
@body_end:
@success:
```

`symjit.disassembly` takes the same arguments and returns the listing as a string. `f` can be a `Func`, `FuncComplex`, or
`SymbolicaFunc`. Two more kernels, `"scalar-f32"` and `"simd-f32"`, are the f32 twins of the scalar and SIMD kernels
(`Application::downgrade_f32`: their constants are listed as floats; not for kernels that call math functions). The
disassembler is part of symjit's Rust library (the cargo feature `disasm`, on by default and in the PyPI wheels).

Each line is an instruction's offset, its bytes (on AArch64 and RISC-V the instruction word) and the
instruction; labels (`@main`, ...) name the branch targets and label references. The machine code is
followed by a data area (the constants and the function table), which the listing shows after `@data:`,
each constant under its label and with its value. `disassemble(f, asm=True)` gives the kernel as assembler
input instead: GNU `as` (Intel syntax on x86-64) assembles it back to the same bytes.

The keyword arguments select what is listed: `body=True`, only the code between the prologue and the
epilogue (the replayed program, between the labels `@body` and `@body_end`; an error if it jumps outside
itself, as the SIMD kernel of a function with branches does when its lanes diverge); `code=False` or
`data=False`, the data area or the code alone; `exact=False`, plain instructions without what makes `as`
encode them exactly as symjit did (`{load}`, `{disp8}`, `.insn`), for code whose operands will be rewritten;
`comments=False`; and `code_prefix`, `data_prefix`, the prefixes of the code and the data labels in the
assembly form (default `.L_`), e.g. to put several kernels into one file:

```python
from symjit import disassembly

body = disassembly(f, "simd", asm=True, body=True, data=False, code_prefix=".Lk0_", data_prefix=".Ld0_")
consts = disassembly(f, "simd", asm=True, code=False, data_prefix=".Ld0_")
```

`dump` of the various `Func` callables writes the raw machine code to a file, and `dumps` returns it as a hex
string; `what='simd'` and `what='fast'` select the other kernels, and `what='asm-scalar'` or
`what='listing-scalar'` (`simd`, `fast`) the disassembler's text. The output of `dump` is a flat binary file
with no header:

```python
f.dump('test.bin', what='scalar')
```

From Rust, `Application::disassemble(kernel, &DisassemblerOptions)` (feature `disasm`) returns the same
text (`DisassemblerOptions::new().asm(true).body(true)`, or `DisassemblerOptions::parse("asm;body")`, the
form `dump` takes after the kernel: `what='asm-simd;body;data=0;code_prefix=.Lk0_'`), and a compiled
kernel (`Application::compiled`, `compiled_simd` after `prepare_simd`, `compiled_fast` after `prepare_fast`;
the type is `symjit::backend::MachineCode`) has its assembler's labels, `labels()`: (offset, name) pairs
sorted by offset. They hold the code's labels (`@main`, `@body`, `@body_end`, the compress-mode entries
`@f_..`, ...), the
constants (`_const_N_`), the function table entries (`_func_op_`, ...) and `@data`, where the data area
starts. The offsets index the bytes `dump` writes (`dumps()` in Rust).

## Verifying the machine code

`symjit.verify(f, kernel=None, warnings=True)` checks the compiled kernels (all of them by default) with
symjit's register verifier (`Application::verify` in Rust, feature `disasm`), a data-flow analysis of the
disassembled code between `@body` and `@body_end`. Errors: an instruction reads a register or a memory slot
that holds a value on no path to it (a scratch register a generator clobbered, a missing load, a register a
call does not preserve), or an output that is not written on every path. Warnings: an instruction none of whose
results (a register, or the stack slots it stores) is read before being overwritten or abandoned, a dead store
(harmless, a wasted instruction). With `verify=True` a warning says whose it is: `the result of MIR instruction k`
or `stored by MIR instruction k` (the program computes a value it never uses: symjit does not remove dead code
from Composer programs or Symbolica evaluators) or `generator code` (an instruction the code generator added). It returns the report and raises
`VerificationError` (a `ValueError`) if a kernel has errors:

```python
from symjit import verify

print(verify(compile_func([x, y], [x + y, x * y])))
```

```
# verify scalar kernel, x86_64: 7 instructions, 0 errors, 0 warnings (no clobber check: compiled without `verify`)
# verify simd kernel, x86_64: 7 instructions, 0 errors, 0 warnings (no clobber check: compiled without `verify`)
```

`verify=True` (any `compile_*`; `ty="...;verify=true"`, the `verify` key in `symjit.toml`, `Config::set_verify`)
compiles every kernel at once and verifies it, and the compilation fails with `VerificationError` if a kernel
has errors; `SYMJIT_VERIFY=1` turns it on for every compilation of the Python package, to check a whole test
suite (`SYMJIT_VERIFY_LISTING=1` adds the failing kernel's listing to the error, `SYMJIT_VERIFY_LOG=<file>`
appends every report to the file, warnings included). In Rust, `Application::verify_all` returns the reports
of all the kernels. It is for testing: it costs
a disassembly and an analysis per kernel (about six times the compilation time of a large kernel).

With `verify=True` there is one more check, for the hardest bugs: a register written in the code of an MIR
instruction that is not that instruction's destination, while it holds a value read later (a generator using a
register as scratch that is in use). The compilation labels each MIR instruction's code with the registers it
defines (`@mir:<index>:<registers>`, labels only: the code is the same); `verify(f)` on a function compiled
without `verify` cannot do this check, and its report says so (`no clobber check`).

Notes: constant tracking lists the instructions that compute a constant from constants, and the math
functions called with constant arguments: what constant folding would remove (symjit does not fold
constants: SymPy and Symbolica fold theirs, but a Composer program, or a Symbolica evaluator such as one
with `pow(1, -1)`, may compute some). A constant comes from the constant pool, an immediate or a
zeroing idiom; parameters are not constants (Symbolica passes its inputs as parameters). A place holds a
constant at a point if on every path its value comes from the same instruction, whose inputs were
constants, so a value carried around a loop (a counter) is not one. The notes follow a `# constants: N
operations on constants (M MIR instructions)` line (with `verify=True` each names its MIR instruction);
they are neither errors nor warnings, and `warnings=False` leaves them out:

```
# verify scalar kernel, x86_64: 20 instructions, 0 errors, 0 warnings
# constants: 3 operations on constants (3 MIR instructions)
note 49: computes a constant from constants (MIR instruction 1)    # vsqrtsd xmm2, xmm0, xmm2
note 5d: computes a constant from constants (MIR instruction 4)    # vmulsd xmm3, xmm2, xmm3
note 74: calls sin with constant arguments (MIR instruction 7)    # call qword ptr [rip+_func_sin_]
```

The analysis is not a proof. Memory is tracked in 8-byte granules relative to `MEM` and `STACK` (and to
registers loaded with their addresses), registers whole; a load through an address it does not follow (an index
register: compress mode's funclet arguments) may read any slot, and requires none; a place written on only some paths may be read (the
two branches of an if/else block each write their own slot, and the select after them reads both); and a write that
keeps the low lanes of a register (`vunpcklpd x, x, y`, `vinsertf128 y, y, x, 1`) is not a clobber.

## The MIR as text

To see the intermediate representation in a pseudo-LLVM textual format (useful for debugging), list the kernel `"bytecode"`. For example:

```python
disassemble(f, "bytecode")
```

The output is (after a header with the configuration)

```
00000	%0 := Mem[0]
00001	%1 := %0 Plus Mem[1] # load/math
00002	Mem[2] := %1
00003	%2 := %0 Times Mem[1] # load/math
00004	Mem[3] := %2
```

`f.dumps('bytecode')` returns it as a string.

## The MIR as JSON

For tools outside symjit, `what='json'` dumps the MIR before complexification and `what='json-complex'`
the MIR of real operations (the complexified MIR of a complex function; a real function has one MIR,
which both write) as JSON:

```python
f = compile_func([x, y], [x+y, x*y], dtype='complex128')
f.dump('f.json', what='json-complex')
```

`symjit.mir_json(sjb, what='json-complex')` returns the same text for a saved function (`f.save(...)`;
its bytes or its file name) without compiling it. The file holds what a saved function holds, so that
symjit can read it back (in Rust, `Application::from_json`; `Application::to_json` writes it). It names
its format (`"format": "symjit-application"`, `"format_version": 2`, or 3 for a program with a `Select`, `Min` or `Max` instruction, which symjit before
2.31.2 cannot read), the symjit version and the library
that wrote it (`producer`, e.g. `"symjit 2.29.5"` or `"symjit-wasm 0.2.1"`); `calls` the kind of each function
the program calls (`"builtin"`, `"sliced"`, `"binary"`, ...), which loading checks against the defined
functions (a missing function, or one of another kind, is an error); `program`
holds the counts (`count_states`, `count_params`, `count_obs`, `count_diffs`, `count_loops`), the
configuration (`config`, every option as set) and the builder's stack size, constants and function
table; `prepared` the kernels to prepare on loading; `mir` the instructions (`code`), the constants
(`consts`) and the labels; `reals` the real locations of a complex function. Every constant is its bit
pattern, `"0x"` and 16 hex digits. The fields are described at the top of `rust/mir/json.rs`.

With `promote=True` or `dag=True`, the kernels with more registers (the AVX-512 kernel on x86-64,
`enable_simd512=True`; the scalar and SIMD kernels on AArch64 and RISC-V) are compiled from a MIR of
their own, the wide MIR; `json` and `bytecode` hold the 14-register MIR the other kernels take.
`what='json-wide'` writes the wide MIR in the same format, with `"pool": "wide"`, the wide MIR's stack
in the builder's `count_stack`, and the MIR complexified for a complex function; `disassemble(f,
'bytecode-wide')` lists it. A function without one (no `promote`, or an AVX2 machine) has no
`json-wide`. It is meant for tools outside symjit (e.g. fragments spliced into a kernel for that
machine) and `load_json` refuses it. The MIR depends on the target: compile with `ty='arm'` for the
AArch64 one on another host, and with `ty='amd;avx512=true'` (and `enable_simd512=True`) for the AVX-512
one on a host without AVX-512.

```python
f = compile_func([x, y], [x+y, x*y], dag=True, ty='arm')
f.dump('f-arm.json', what='json-wide')
```

`symjit.load_json(src)` loads a function back from its JSON: the file `dump(path, what='json')`
writes, or the text `mir_json(sjb, what='json')` returns (`src` is a file name, or the text itself). It
takes `eqs` and `defuns` as `load_func` does and compiles the function the same way. The JSON of a
complex function's complexified MIR (`'json-complex'`) cannot be loaded, as a saved complexified
function cannot.

```python
from symjit import load_json

f = compile_func([x, y], [x+y, x*y])
f.dump('f.json', what='json')
g = load_json('f.json')      # g(x, y) == f(x, y)
```
