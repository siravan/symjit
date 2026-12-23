## Code Inspection

`symjit.disassemble(f, kernel)` prints the machine code of a compiled function (`Func`, `FuncComplex` or
`SymbolicaFunc`), and `symjit.disassembly(f, kernel)` returns it as a string. `kernel` is `"scalar"` (the
default: one point a call), `"simd"` (the vectorized kernel) or `"fast"`, or `"scalar-f32"` / `"simd-f32"`,
the f32 twin of the scalar or SIMD kernel (`Application::downgrade_f32`: its constants are listed as floats;
not for kernels that call math functions); the listings come from symjit's own
disassembler (the Rust library's cargo feature `disasm`, built into the PyPI wheels), so no external tool is
needed. For example,

```python
from symjit import compile_func, disassemble
from sympy import symbols

x, y = symbols('x y')
f = compile_func([x, y], [x + y, x * y])
disassemble(f)
```

prints (on x86-64; shortened)

```
# symjit scalar kernel, x86_64, 192 bytes: code 0x0..0xb8, data 0xb8..0xc0
@self:
       0:  55                push rbp
       1:  4881ec30000000    sub rsp, 48
...
@main:
      63:  4881eca0020000    sub rsp, 0x2a0
      6a:  4881e4c0ffffff    and rsp, -64
      71:  488bdc            {load} mov rbx, rsp
      74:  c4c17b105500      vmovsd xmm2, qword ptr [r13]
      7a:  c4c17b104d08      vmovsd xmm1, qword ptr [r13+0x8]
      80:  c4e36b58d9        vaddsd xmm3, xmm2, xmm1
...
```

Each line is an instruction's offset, its bytes (on AArch64 and RISC-V the instruction word) and the
instruction; labels (`@main`, ...) name the branch targets and label references. The machine code is
followed by a data area (the constants and the function table), which the listing shows after `@data:`,
each constant under its label and with its value. `disassemble(f, asm=True)` gives the kernel as assembler
input instead: GNU `as` (Intel syntax on x86-64) assembles it back to the same bytes. A function can be
compiled for another architecture (`ty="arm"`, `"riscv"`, `"amd"`) to inspect its code on any host without
running it.

More keyword arguments select what is listed: `body=True`, only the code between the prologue and the
epilogue (the replayed program, between the labels `@body` and `@body_end`; an error if it jumps outside
itself, as the SIMD kernel of a function with branches does when its lanes diverge); `code=False` or
`data=False`, the data area or the code alone; `exact=False`, plain instructions without what makes `as`
encode them exactly as symjit did (`{load}`, `{disp8}`, `.insn`), for code whose operands will be rewritten;
`comments=False`; and `code_prefix`, `data_prefix`, the prefixes of the code and the data labels in the
assembly form (default `.L_`), e.g. to put several kernels into one file:

```python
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

### Verifying the machine code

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
from symjit import compile_func, verify
print(verify(compile_func([x, y], [x + y, x * y])))
```

```
# verify scalar kernel, x86_64: 7 instructions, 0 errors, 0 warnings
# verify simd kernel, x86_64: 7 instructions, 0 errors, 0 warnings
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

To see the intermediate representation in a pseudo-LLVM textual format (useful for debugging), pass `what='bytecode'`. For example:

```python
x, y = symbols('x y')
f = compile_func([x, y], [x+y, x*y])
print(f.dumps('bytecode'))
```

The output is

```
#!
00000	%0 := Mem[0]
00001	%1 := Mem[1]
00002	%2 := %0 Plus %1
00003	Mem[2] := %2
00004	%3 := %0 Times %1
00005	Mem[3] := %3
```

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
f.dump('f.json', what='json')
g = symjit.load_json('f.json')      # g(x, y) == f(x, y)
```
