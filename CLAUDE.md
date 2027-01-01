# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Symjit (2.32) is a JIT compiler that turns SymPy/Symbolica
expressions into machine code (AMD64 with SSE/AVX/AVX2/AVX-512, ARM64/NEON, RISC-V64) without LLVM. It is a
Rust `cdylib`/`rlib` (`rust/lib.rs`, crate `symjit`) wrapped by a thin Python package (`python/symjit`) that
talks to it over a C ABI with `ctypes`. The crate also has a public Rust API (`Compiler`, `Translator`,
`Composer`, `Expr`, `Applet`, `Application`, `Config`, `Defuns`, `Matrix`, ...; see the `pub use` list in
`lib.rs`), and `symjit::backend` re-exports the internals an outside code generator needs (`Generator`,
`Mir`, `Builder`, `Complexifier`, `Reg`, `Loc`, ...; used by
[symjit-utils](https://github.com/siravan/symjit-utils)). Prose docs are in `docs/`
(COMPILATION, COMPOSER, FUNCTIONS, INSPECTION, OPTIMIZATION, SYMBOLICA, COMPANIONS).

Branches: `v232` is the main branch (the 2.32.x line; GitHub's default): new work branches off it and
is merged into it. Each earlier minor version has its own maintenance branch: `v231` (2.31.x), `v230` (2.30.x), `v229`
(2.29.x), `v228` (2.28.x), `v227` (2.27.x).

## Build, test, run

```bash
cargo build --release --lib                  # -> target/release/libsymjit.so
cargo test --release                         # ~2550 unit + integration tests
cargo test --lib amd::tests                  # one module; add a test name to run a single test
cargo test --release --test call_capacity    # one integration test file
```

`tests/kernels.rs` writes a `test.bin` in the working directory; neither it nor `Cargo.lock` is part of the
repository.

Build with `--lib`, or the `profiler` bin (`profile/profiler.rs`, a Samply driver that reads
`3loop_instructions_2.txt` from the working directory) is built too. Cargo features: `async` (**default**,
the lockstep/coroutine evaluation, `rust/lockstep.rs`, corosensei), `sympy` (**default**, the C interface the
Python package calls, `rust/sympy.rs`; without it the library has only the Rust API), `symbolica`, `libm`
(links the C library's complex functions instead of num_complex's formulas), `disasm` (the
disassembler, `rust/disasm/`: `Application::disassemble`, `dump(.., "asm-<kernel>" | "listing-<kernel>")`;
and the register verifier, `rust/disasm/verify.rs`: `Application::verify`, `dump(.., "verify-<kernel>")`,
the `verify` option; enabled for the wheels in `pyproject.toml`; `cargo test --features disasm` adds
`tests/disasm.rs`, `tests/verify.rs` and the decoder tables, regenerated from the encoding tests by
`rust/disasm/gen_tests.py`).

Integration tests take their options from `tests/symjit.toml` through `tests/common/mod.rs` `base_config()`
(it sets `SYMJIT_TOML` once); every `Config` in `tests/` must come from it, so that a `symjit.toml` in the
working directory cannot change the tests. List every key in that file: a missing one reads as 0/false.
Note that it sets `symbolica = true` (inputs are parameters): tests of `Compiler`/`Expr` models call
`config.set_symbolica(false)`.

Cross-testing under qemu-user (needs the two Rust targets, `gcc-aarch64-linux-gnu`,
`gcc-riscv64-linux-gnu`, `qemu-user`):

```bash
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -cpu max -L /usr/aarch64-linux-gnu" \
    cargo test --release --target aarch64-unknown-linux-gnu      # also `-cpu cortex-a57` (no FCMA)
CARGO_TARGET_RISCV64GC_UNKNOWN_LINUX_GNU_LINKER=riscv64-linux-gnu-gcc \
CARGO_TARGET_RISCV64GC_UNKNOWN_LINUX_GNU_RUNNER="qemu-riscv64 -L /usr/riscv64-linux-gnu" \
    cargo test --release --target riscv64gc-unknown-linux-gnu
```

RISC-V has only the scalar kernel: tests that need SIMD kernels are
`#[cfg_attr(target_arch = "riscv64", ignore = ...)]`; tests that run x86 code (`tests/sse_complexify.rs`)
are `#![cfg(target_arch = "x86_64")]`, `tests/bug_fp_preserve.rs` is aarch64-only, and
`tests/win64_nonvolatile.rs` is Windows x64-only.

On Windows the library is `symjit.dll` and the Python package loads `python/symjit/_lib.cp312-win_amd64.pyd`.
Linux and macOS cannot catch Win64 calling-convention bugs (see "Win64 non-volatile registers" below), so
run the tests on a Windows x64 machine after changing the AMD prologues, epilogues or register saves.

### Python

The package does **not** build the library on import: `python/symjit/engine.py` loads the
`python/symjit/_lib.*.so` (`_lib.*.pyd` on Windows) whose name matches the platform. After changing Rust code, copy the fresh library
over it (a stale `_lib*.so` is the most common reason for Python tests failing after a Rust fix):

```bash
cp target/release/libsymjit.so python/symjit/_lib.cpython-312-x86_64-linux-gnu.so
PYTHONPATH=python python -B -m unittest discover -s python/tests      # all Python tests
SYMJIT_FUZZ_SEEDS=1500 SYMJIT_FUZZ_START=5000 python python/tests/test_fuzz.py   # bigger fuzz run
```

Tests that use the `symbolica` package are skipped without it. Unlicensed (restricted mode), Symbolica
locks a thread permit in `$XDG_RUNTIME_DIR`, which must be writable ("Could not acquire Symbolica thread
permit" otherwise).

`python/tests`: `test_regressions.py` (a minimal repro per fixed bug; `expectedFailure` = known open bug),
`test_fuzz.py` (random expressions × ~10 option sets against numpy; `SYMJIT_FUZZ_VERBOSE=1` prints each case,
needed to find a process-aborting panic), `test_composer_fuzz.py` (the `Composer` interface against a numpy
interpreter, one subprocess per family), `test_accuracy.py`/`accuracy_cases.py` (ulp errors against mpmath),
`test_api.py` (the public API against independent references: `Func` calling conventions, `compile_ode`/
`compile_jac` with `solve_ivp`, CellML models in `examples/cellml`, save/load, `callable_quad`/`callable_filter`,
`defuns`, `Sum`/`Product`, `coroutines`, Symbolica evaluators; its `expectedFailure` tests state open bugs),
`test_symbanafis.py` (the cases of a symjit-vs-SymbAnaFis benchmark through SymPy and Symbolica against mpmath's values in `tests/data/symbanafis`, written by `make.py` there; `tests/symbanafis.rs` is the Rust half, which also loads the programs Symbolica saved), `test_identities.py` (identities between transcendental functions, those of `examples/identities.py`, at random points for ~300
combinations of options), `test_special_values.py` (NaN/Inf/±0/subnormals), `test_stable_math.py`, `test_disasm.py`, `test_verify.py`
(`symjit.verify` and `verify=True`), `test_legacy.py`
(runs every example listed in `examples/legacy.sh`, each in its own process, and expects
`<validation passed>`; an example needing a missing `symbolica`/`matplotlib`/`scipy` is skipped),
`test_properties.py` (every execution path and option gives the bytecode interpreter's bits with
`fastmath=False`; identities in ulps), `test_emulated.py` (opt-in, `SYMJIT_EMULATED=1`: cross-compiles the
library for aarch64 and riscv64, into `$CARGO_TARGET_DIR` if set, and runs ~180 models through
`emulated_driver.c`, the C interface as `engine.py` calls it, under qemu-user (ARM64 on `max` and on
`cortex-a57`, without FCMA), against this machine's bytecode interpreter; the model, type and option word
are recorded from the package's own `compile`/`translate` calls; needs the cross tools listed above).
qemu does not catch everything (the aarch64 instruction-cache bug of PR #43 passed under it): test on
the real machines before a release.

Config defaults come from `Config::default()` in `rust/config.rs`, overridden by a `symjit.toml` in the working
directory or the file named by `SYMJIT_TOML`. Python options (`opt_level`, `use_simd`, `enable_simd512`, `cse`,
`fastmath`, `fast_complex`, `compress`, `compact`, `direct`, `stable_math`, `coroutines`, ...) are packed into a
bit field in `RustyCompiler.__init__` (`engine.py`) that must match the constants at the top of
`rust/config.rs` (`stable_math` is `0x0800_0000`, `coroutines` `0x4000_0000`, `ultra` `0x8000_0000`, the last bit;
new options go in `Config::opt_ext`, 64 bits, with `test_ext`/`set_ext`, saved from `.sjb` version 5 and as
`opt_ext` in the JSON/TOML options: so far `promote` `0x1`, `dag` `0x2`, `avx512` `0x4`, `verify` `0x8`, `inline_math` `0x10`, `inline_math_all` `0x20`). `ty` strings: `native`, `amd` (AVX code if the host has AVX and FMA,
else SSE; on a host that is not x86-64 always AVX, x86-64-v3: `Config::cpu_has_avx`),
`amd-avx`, `amd-sse`, `arm`, `riscv`, `bytecode`, `debug`, or a `.toml` path; `Config::from_name` also takes
`"native;key=value;..."`. `coroutines=True` turns on lockstep evaluation with fixed `yield_every` 10000 and
`lockstep` 256. `measure(...)` keys: `ker-scalar-size`, `ker-simd-size`, `ker-fast-size`, `mir-size`,
`mir-bytes`, `stack-size`, `async`, `version`. Saved `.sjb` files are version 6 if the MIR has a `Select`, `Min` or `Max`
(2.31.2, `Mir::needs_new_format`; JSON format 3), so that older versions refuse them, and else version 5 (JSON 2). Version 5 (2.29.5 on: after the
version, the body's length, then the body, then an FNV-1a checksum of everything before it, checked
before parsing (`fnv1a64`, `write_checked`/`read_checked_body` in `runnable.rs`; symjit-wasm writes the
same); the body starts with the library that wrote the file, `Application::PRODUCER`, e.g. `symjit 2.29.5` or `symjit-wasm ...`;
the `Config` adds `opt_ext`, the second, 64-bit option bitmap (`opt`'s 32 bits are all used);
at the end, each called function's kind, `Config::call_kind`, which `load`/`from_json` check against the
configuration's `Defuns`: a missing function or one of another kind is an error; a version above 6 is
refused; `Application::sjb_producer` reads the header). Version 4 (2.27–2.29.4: the `Config`
holds the stack limit and argument count) is checked for missing functions only; version 3 (2.22–2.26, e.g. pyAmpliCol's kernels, symjit
2.26.4) has neither, and loads with the defaults since 2.28.1 (`tests/sjb_version3.rs`; before, version-3
files failed with `invalid magic number (Program)`). `Application::read_sjb` reads one without compiling it.

### PyPI wheels

The library uses no Python API (ctypes, `binding = "NoBinding"`), so one wheel per platform serves every
Python ≥ 3.10: `setup.py` overrides `bdist_wheel.get_tag` to tag it `py3-none-<platform>` (everything else
is in `pyproject.toml`). `.github/workflows/wheels.yml` builds them with cibuildwheel (once, with CPython
3.12; `[tool.cibuildwheel]` in `pyproject.toml`) for Linux x86-64/aarch64 (manylinux_2_28 image, then
`auditwheel repair` sets the manylinux tag), Windows AMD64 and macOS arm64 (built and tested on our own runner, label `symjit-m4`, without cibuildwheel; no Intel Mac wheels since 2.31.2), runs the Python suite
against the installed wheel on 3.10–3.15 (macOS: 3.12 only), and on a published GitHub release uploads wheels and sdist to
PyPI (trusted publishing, environment `pypi`). The tests find the installed package when
`SYMJIT_PYTHON_PATH` points away from `python/`. Don't rename wheels by hand: the tag inside
(`*.dist-info/WHEEL`) must match the file name (`python -m wheel tags` refuses otherwise), and a Linux
wheel's tag must come from `auditwheel`, not the build machine's guess (2.29.0's "manylinux_2_34" wheel
needs glibc 2.35, and its "universal2" macOS wheel is arm64 only). conda-forge builds its own packages
from the sdist. cibuildwheel only checks that each wheel loads and runs; the suite runs in the
`python-versions` job, where a failure no longer loses the wheel. `test_accuracy.py`'s bounds are
glibc's: a bound below 4 ulp is raised to 4 (`SYMJIT_ULP_FLOOR`; 0 keeps the table's), because other
platforms' math libraries are less accurate (Windows' cbrt, macOS' tan, sin/cos of large arguments).

Examples (`examples/*.py`) double as smoke tests and take options through `examples/util.py`;
`examples/claude/` holds larger studies; `bench/run.py` (`bench/README.md`) times workloads against a
per-host baseline (run by hand, not in the test suite).

## Architecture (the pipeline spans many files)

1. **Python front end** (`structure.py`): converts SymPy expressions to a JSON tree (`Tree`/`Const`/`Var` nodes,
   `ifelse`, `Sum`/`Product` loops). `expr()` does not memoize, so shared subexpressions are expanded in the JSON
   and re-shared later by the Rust CSE. `func.py` (`Func`, `FuncComplex`, `SymbolicaFunc`) wrap a compiled
   application; `ode.py`/`composer.py` add ODE right-hand sides and the low-level `Composer` builder;
   `disasm.py` lists kernels through the Rust disassembler (feature `disasm`). `compile_evaluator` takes
   Symbolica evaluators or their instruction text (`([instructions], temp_count, [constants])`, parsed by
   `parser.rs`/`instruction.rs`).
2. **FFI and model** (`sympy.rs`, `model.rs`, `parser.rs`, `applet.rs`): `compile`/`translate`/`dump`/`measure`
   are `extern "C"` (feature `sympy`); a Rust panic here aborts the Python process. Two translators turn
   instructions/Composer calls into a program: `IndirectTranslator` (`compiler.rs`; builds a `Node` tree
   through `builder.rs`, which also rewrites some patterns, e.g. `x**1.5`, `x * i` → `times_i` in complex
   mode) and `DirectTranslator` (`composer.rs`; emits MIR directly; needed for kernel loops).
3. **MIR** (`mir.rs`, `serializer.rs`, `block.rs`): a linear register IR with `Reg::Gen(n)`, `Reg::Static`,
   `Reg::Raw(n)` (machine register n, only read: see compression mode), and two reserved scratch registers,
   `Reg::Ret` (call results, first argument) and `Reg::Temp` (imaginary part of call arguments/results,
   constants loaded by fused ops). `mir/peephole.rs` (`optimize_peephole`, FMA/recip/
   save-load/times2 fusions) runs at opt level ≥ 1; `allocator.rs` (levels 2–3) and `compactor.rs` (reuses
   `Stack[..]` slots) follow. `promote` (`opt_level` 3 implies it) adds `bridge.rs` (`BridgeAllocator`:
   stack slots into free registers, then `coalesce.rs`), and `dag` (`dag.rs`) allocates straight-line real
   programs of any size as a DAG instead (others go to the bridge; with `fastmath`, `Program::fuse` makes the
   FMAs the peephole misses, when compiling only: a loaded MIR keeps its operations; `DagAllocator::fragment` makes funclet bodies, for
   2.32's math functions); `Builder::prepare_kernel_mirs` makes the kernels'
   MIRs, compiling and loading alike: the shared (saved) MIR of 16 registers, and copies for kernels with
   more (the wide MIR: x86-64 AVX-512, AArch64/RISC-V every kernel; the fast-complex one at level 3).
   An application holds its MIRs in `Application::mirs`, a `MirLibrary` (`mir/library.rs`) of one MIR
   per `MirKind` (`Shared`, which `bytecode` shares; `Original`, a complex program's before
   complexification; `Saved`, `Wide`, `FastComplex`); the builder makes the copies and hands them over
   (`Builder::optimize_mir`, `prepare_kernel_mirs` return them). Each MIR carries its stack
   (`Mir::count_stack`, not serialized; `None` is the program's, `Builder::stack_size`; the generators
   take `Builder::stack_of(mir)`); `Builder::count_stack` is the stack of the MIR `save` writes, which
   is what a file holds.
   `mir/interpreter.rs` is the bytecode interpreter. Complex numbers:
   `complexify.rs` lowers complex MIR to real MIR, while "fast complex" uses packed-`f64x2` generators
   (`amd/complex.rs`, `arm/complex.rs`).
4. **Code generation**: the `Generator` trait (`generator.rs`) per architecture and kernel flavor:
   `amd/{scalar,sse,vector(f64x4),vector_f64x8,complex}.rs`, `arm/{scalar,vector,complex}.rs`,
   `riscv64/mod.rs`. Instructions go through `amd::asm::Amd` (byte-level x86 encoder; VEX, and EVEX in
   `f64x8.rs` `Prefix`) or the `arm!{}`/`rvv!{}` macros. `assembler.rs` holds the byte buffer, labels and
   jump patching; `machine.rs` maps it executable; `runnable.rs` (`Application`) owns the kernels.
   `Mir::rerun` replays the MIR into a generator.
5. **Kernels**: each function is compiled up to three times — `scalar` (one point), `simd` (vectorized calls,
   rayon threads over chunks), and `fast` (register arguments, few inputs). `ty="bytecode"` interprets the
   MIR. Machine code is followed by a constant pool (constants and function pointers), so raw dumps do not
   disassemble cleanly to the end: `MachineCode::labels()` (the assembler's labels, kept by
   `Generator::take_labels`) has `@data` where the pool starts (`Builder` calls `Generator::mark_data`, a
   no-op in `Complexifier`, which writes MIR). A SIMD kernel with diverging lanes (`simd_branch=false`)
   returns non-zero and `evaluate_matrix` recomputes those rows with the scalar kernel.
   **f32 kernels** (`rust/downgrade.rs`, `{amd,arm,riscv64}/downgrade.rs`; riscv64: scalar only): `downgrade_f32` /
   `dump(.., "scalar-f32" | "simd-f32")` (listed by `disassemble("simd-f32", ..)`, feature `disasm`) rewrite a compiled kernel's machine code to f32 (same lengths
   and offsets: the scalar kernel in the low half of each 8-byte slot, the SIMD kernel with twice the
   lanes, called with half the index). An instruction a generator starts to emit needs a rule there
   (and a GNU `as` pair in its tests), or f32 kernels using it are refused. The SIMD kernels' row-major copies
   (Symbolica convention, third argument nonzero: `evaluate_matrix` of f64 rows; `prologue_symbolica` from
   `@rows` to `@main`, `epilogue_symbolica` from `@rows_out` to `@done`) are not rewritten: the f32 kernel's
   `@rows` becomes `mov eax, -1; jmp @done` (`movn x0, #0; b @done`), so it returns -1 there; the generators
   keep at least `ROWS_STUB` bytes from `@rows` to `@main` (`amd/downgrade.rs`, `arm/downgrade.rs`).
6. **Compression mode** (`compress=True`, `topology.rs`, `statement.rs`): repeated expression shapes become
   funclets, called with their arguments in the funclet's spill area; the `_ultra` entry (all arguments
   stack slots) gets their slot numbers packed into GPRs (`SUBROUTINE_ARGS` in `amd/mod.rs`). Every x86-64
   kernel and the NEON SIMD kernel use `ultra`; the AArch64 scalar and fast-complex generators (and RISC-V)
   ignore it: they pass the arguments as in the plain call and leave the `_ultra` entry empty (it falls
   through to the plain one), so the MIR and `.sjb` files are the same either way. On AArch64 a plain
   argument load is one 4-byte instruction like a packing `movz`/`movk`, so packing saves no code there and
   costs 2-3 instructions per argument; on x86-64 a plain load is 8-9 bytes against ~2.5 packed, and large
   kernels (GL107795: 969 to 605 KB) run up to 20% faster on Zen 5 (2.31.1).
   The plain entry (`SaveArgs`) saves the arguments the caller passed in registers (argument i in machine
   register i, each generator up to its own count). `promote` allocates the main body and each funclet
   on its own (`BridgeAllocator::run_compressed`) and lowers `SaveArgs` to moves from `Reg::Raw(i)`
   (machine register i in every generator's `ϕ`; complexified, a complex `Raw(i)` is the pair `Raw(2i)`,
   `Raw(2i+1)`) into the slots or their registers, for the arguments every kernel takes in registers
   (`Config::register_args`: x86-64 16 real, 8 complex; AArch64/RISC-V 32 and 16), and a `SaveArgs` with
   `first` for the rest (`Generator::save_args_from`). A `Gen` that is some kernel's `Raw(i)`
   (`BridgeAllocator::raw_alias`) stays live until argument i is read. The lowered MIR is never saved:
   `save` writes the MIR from before the bridge pass (`MirKind::Saved`, with its stack; uncompacted, so
   loading compacts it again), and a loaded application lowers it for its own target; `Mir::validate`
   refuses `Raw` and `first` (their bytes, `REG_RAW` and `SAVE_ARGS_FROM`, exist for the in-memory code
   only). The complexified scalar kernels take complex arguments as pairs (x86-64 8, AArch64 16), like
   the SIMD kernels.
7. **Stable math** (`stable_math`, `complexify.rs` `stable_*`): range-safe complex division, `1/z`, `abs` and
   `sqrt`, and negative integer powers, inlined in the complexified MIR with power-of-two scaling (exact, so
   in the normal range the bits equal the default code's). The scale factor `k` of an infinite divisor is 0, so the
   scaled numerator is 0 (or NaN), and `stable_scale_divisor` (three copies: `complexify.rs`, `{amd,arm}/complex.rs`) clamps the scaled divisor to
   [-2, 2] so that the quotient is 0; a NaN stays. `stable_divide` puts the scaled numerator in
   `Gen(0)`, `Gen(1)` and the divisor in `dst`, except for a destination that is not a `Gen` pair (`Left`,
   whose parts are `Ret` and `Temp`: a quotient passed straight to a call by the indirect translator at
   opt level ≥ 1): then the numerator goes to `dst` and the divisor to `Gen(0)`, `Gen(1)`, because the
   generators' `divide_complex` uses `Reg::Temp` as scratch (tests/stable_divide_call_argument.rs).
8. **Lockstep** (feature `async`, `lockstep.rs`): `_yield_` calls inserted every `yield_every` MIR nodes let
   `evaluate_matrix` run `lockstep` points as corosensei coroutines, so each code segment stays in cache.
9. **Exponent-field operations** (`UniOp::Pow2i`/`GetExp`/`GetMant`, 2.31; internal: no front end emits
   them, only the inlined math functions of item 12): defined bit for bit by `utils::pow2i`/`getexp`/
   `getmant` (the interpreter calls them), so every backend gives the same bits for every input. x86 uses
   `vpsllq`/`vpsrlq` and RIP-relative constants that `predefined_consts` emits only when referenced
   (`Assembler::is_referenced`, so other kernels do not change); ARM loads its constants from the constant pool, after the program's (`ExponentConsts`,
   `Generator::set_count_consts`), into T2 (v31, outside every pool); RISC-V uses t0/t1 and, for `pow2i` with `dst` = `s1`, fs11 (Gen(29), outside
   every pool but callee-saved: kept in t1 around its use; `ft11` is Gen(17), in the wide pool). Complex
   generators apply them to the real part and return a real. The `Generator` trait's methods panic by
   default (outside generators never get them from symjit's own MIR); `downgrade_f32` refuses kernels
   with them (`Mir::has_exponent_ops`). Tests reach them through MIR JSON (a model's `floor` replaced,
   `tests/exponent_ops.rs`).
10. **Register verifier** (`rust/disasm/verify.rs`, feature `disasm`; `Application::verify`, Python
   `symjit.verify`): a data-flow analysis of a kernel's body (`@body`..`@body_end`) on the disassembler's
   text, per architecture a rule per instruction (what it reads and writes) and the calling conventions.
   Errors: a read of a register or `Mem`/`Stack` granule valid on no path (may-analysis: an `ifelse`'s select
   reads slots each branch writes), an output not written on every path, an instruction without a rule;
   warnings: dead stores (backward liveness); notes: constant tracking (`check_constants`, a forward analysis
   of which instruction defined the constant each place holds: pool loads, immediates, zeroing idioms; not
   the parameters), the operations and math calls on constants only, i.e. what constant folding would
   remove (`Report::constants`, after a `# constants` line). Funclets are summarized; general registers holding a constant
   or an address (`add x9, x24, #k`, `lui`/`addi`) are tracked in straight-line code, so stores through them
   and the result pointers passed to calls (complex functions, the kernel convention's `Stack[4]`) count.
   `verify` (`opt_ext` `VERIFY`; `verify = true` in `tests/symjit.toml`, Python `verify=True` or
   `SYMJIT_VERIFY=1`) compiles and verifies every kernel at once (`Application::verify_all`) and fails the
   compilation on errors (`SYMJIT_VERIFY_LOG=<file>` appends every report): run the suites with it after
   changing a generator. `tests/load_fuzz.rs` logs many errors under it: corrupted programs, rejected. With it, `Mir::rerun` labels each MIR instruction's code
   `@mir:<index>:<machine registers>` (`Mir::verify_defs`, `Generator::machine_reg`: each generator's `ϕ`;
   labels only, same bytes), and the clobber check runs: an FP register written (whole) in that code, not
   among its destinations, and live at its end is an error (scratch writes into live registers, the bug
   class the other rules miss when the value was read before). A generator that emits a new instruction needs its rule
   there (or the verifier reports `no verifier rule`).

11. **Selects** (2.31.2): `Node::Ternary` in the tree, `Instruction::Select { dst, cond, true_val, false_val }` in the
   MIR (op code 17), its condition a comparison's mask in a register. The children are compiled in decreasing
   Ershov order; the node needs max(e1, e2 + 1, e3 + 2) registers (`Node::calc_ershov_ternary`,
   `Block::trim_ternary`). `IfElse`, its condition in a stack slot, comes only from files saved by older versions,
   pacrunner's fragments and `@complex_root`; the bridge and `dag` turn it into a `Select`. `Generator::select` must not
   use `Reg::Temp` where `dst` or an operand may be it (complexified MIR; only the trait's default for `amd-sse` does)
   and must allow `dst` to be any operand. An expression read more than once by a builder rewrite (`sign`,
   `heaviside`) goes through `Block::share`: cloning the tree doubles it at every level of nesting.
   `BinOp::Min`/`Max` are `a < b ? a : b` and `a > b ? a : b` bit for bit everywhere (not ARM's `fmin` or RISC-V's `fmin.d`),
   so they are not commutative. Tests: `tests/select.rs`.

12. **Inlined math functions** (`rust/libm/`; options `inline_math`, `opt_ext` `0x10`, and `inline_math_all`, `0x20`; both off by
   default): `exp`, `ln`, `log10`, `sin`, `cos`, `tan`, `cot`, `sec`, `csc`, `sinh`, `cosh`, `tanh`, `coth`, `sech`, `csch`, `arctan`, `arctanh`, `erf` (symjit's names; `erf` real only) as fragments of MIR, `<name>.json` (`Mem(0)` to
   `Mem(1)`, straight-line; "symjit-application" files, which `Application::from_json` loads too, with a `function` object: the name and
   each argument's limit, outside which a file loaded alone is wrong; compiled in with `include_str!`), and `cplx_<name>.json`, the complex ones (parts in `Mem(0)`, `Mem(1)`, results to `Mem(2)`, `Mem(3)`; the real functions they need are written into them), which `DagAllocator::fragment` gives a
   kernel's registers. `libm::inline`, the last pass (`Builder::inline_math`, called by `Application::with_mir`,
   after complexification), copies a finished MIR with `call sin` as `call @libm_sin`, a
   funclet at its end; the copies are MIRs of their own: `MirKind::MathSimd` (the SIMD kernel's; the only one with `inline_math`),
   `MathShared` (scalar, fast, interpreter) and `MathWide` (scalar on AArch64/RISC-V). `Shared`, `Wide` and what `save` and `dump` write never
   change. Their added constants are in `Mir::consts` only (`Builder::consts_of`). `sin`, `cos`, `tan`, `cot`, `sec` and `csc` hold below `limit` (2^30): a test at the
   call sends other arguments to the C function, and mixed SIMD lanes to the scalar kernel (`simd_branch`: all lanes to the C
   function). Complex programs: the test is on both parts,
   and before it one for real arguments (`im = 0` in all lanes: front ends such as FastSecDec mark no parameter as real), which
   call `cplx_<name>_re.json`, the real function with a zero of the right sign (made from the argument's zero: for `im != 0`, which only a
   file loaded alone can get, the result's imaginary part is meaningless). That branch, to a label `@libm_re_<k>`, never stops a SIMD
   kernel when the lanes differ (`libm::any_lanes`, for the generators' `branch_if`); with `inline_math_all` its label is `@libm_real_<k>` and it does, so that each
   row has the function it has alone. `inline_math_all` compiles the scalar kernel from the complexified MIR, also with `fast_complex`. Only with FMA
   (`Config::may_inline_math`: not `amd-sse`); user functions shadow the library's. On the cuts of the complex
   `arctan` and `arctanh` the fragments ignore the sign of a zero, as num_complex's functions do (C and numpy do not): change both or neither, because the
   last rows of an array come from the C functions. With `inline_math_all` every kernel and the interpreter (whose fused operations are fused, `utils::fma`) have the same
   bits; in complex programs only the functions do, because the interpreter does not fuse complex products and quotients and NEON fuses
   them differently. `mir::is_leaf_funclet` names the funclets that ARM and RISC-V call without saving the return address on the stack:
   a fragment must call nothing, neither a funclet nor (as in any funclet) a C function; the verifier checks it.
   The fragments are written from `source.rs`, generic functions that only the tests compile (`f64` is the reference, `trace.rs`
   the writer): after changing it run `SYMJIT_LIBM_WRITE=1 cargo test --release --lib libm::tests::up_to_date` and, with mpmath,
   `python rust/libm/points.py --count 100000 --write` (the accuracy study, and `points.txt`, `points_complex.txt`, the tests' points). Tests:
   `rust/libm/tests.rs`, `tests/inline_math.rs`, `python/tests/test_inline_math.py`, `python/tests/test_identities.py`.

## Things that bite

- **Comparisons with a NaN**: on x86-64 `gt` and `geq` are true (`vcmpnle`, `vcmpnlt`), elsewhere false; `lt` and `leq`
  are false everywhere. Code that must agree on every target uses `lt`/`leq` with the operands swapped.

- **Logarithm names**: symjit's `ln` is the natural logarithm and `log10` the decimal one. `log` depends
  on the route: through the `Composer` and Symbolica (`Config::composer_fun`, `symbolica_fun`) it is
  `ln`; in models (SymPy, CellML JSON, `Expr` trees) a real `log` is the decimal one (`VirtualTable`'s
  `log`, C's `log10`) and the complex `cplx_log` the natural one.
- **User functions shadow built-ins**: `Config::user_func` finds the user's function for a call (`op`, or
  `cplx_<op>` in a complex program), `Config::call_by_register` picks its calling convention by its kind,
  and `Mir::find_op` looks the user's up first. The builder's `power`/`sign`/`cbrt` rewrites are skipped
  for a shadowed name. Operators (`config.rs` `UNARY`/`BINARY`) cannot be redefined.
- **`Reg::Temp`/`Reg::Ret` aliasing**: many generator methods load a constant into `Temp` and then read
  `s1`; if `s1 == Temp` the source is destroyed. Peephole fusions must not fuse when an operand is `Temp`.
  Prefer RIP-relative operand forms (`*_label` assembler methods) over scratch registers.
- **`branch_if(cond, label, is_else)`** jumps when `cond` is *not* zero if `is_else` is true, and when it is
  zero otherwise — the opposite of what the name suggests.
- **Kernel-convention calls** (`Config::is_kernel_func`: recursive functions, `@self`, applets) take their
  arguments in the `__Arg` stack slots, not in `Left`/`Right`. Native recursion has no depth check.
- **Real kernels and complex-only operations**: the real generators leave `times_i`/`times_neg_i` empty;
  `Mir::times_i` emits `xor` for real kernels instead. A generator method that emits nothing leaves its
  destination register holding a stale value.
- **Stack slots**: a peephole that removes a `Save` to `Stack[k]` must know `k` is never loaded again; the
  compactor panics with `cannot find Stack[..]` otherwise.
- **Translators**: kernel loops need the direct translator (`config.set_direct(true)`); the indirect one does
  not reassign temporaries, and the loop never ends. The direct translator panics on the function names
  `"minus"`/`"divide"` (`operation.rs`): use `append_div` and an added negation.
- **`Application::call`** returns an empty vector for `ty="bytecode"` (it runs only compiled kernels).
- **ODE models have no vectorized form** (JSON models with `odes`, `count_diffs > 0`): the indirect kernels'
  stack frame holds only the states and observables, and the derivatives were written past it (stack
  corruption). `execute_vectorized`/`execute_matrix` refuse them (Python: a `ValueError`), and
  `Application::exec_vectorized` asserts. Call such models one point at a time, or rewrite the JSON so the
  derivatives are observables.
- **RISC-V immediates**: the `rvv!` macro masks immediates to their field width without a range check; a
  value that may not fit (e.g. an argument count up to `SLICE_CAP` = 2048) must go through `li`, and offsets
  through the `load_*`/`save_*` helpers, which switch to `li` + `add` above 2047.
- **`Complexifier::generic_complex_divide`** (the `Mir::rerun` fallback when a generator's `divide_complex`
  returns false) uses `re(Temp)` = `Gen(0)` as scratch, which holds live values in complexified MIR (e.g.
  `stable_divide`'s scaled numerator). All built-in generators implement `divide_complex`, so it is unused
  by symjit itself; outside generators should implement `divide_complex`.
- **`amd/mod.rs` register choices**: `MEM=R13`, `IDX=R12`, `STATES=R14`, `PARAMS=R15`, `STACK=RBX`, RBP is the
  frame pointer. The assembler handles the RSP/R12 (SIB) and RBP/R13 (mod=00) cases.
- **Win64 non-volatile registers**: Windows x64 requires a function to preserve the low 128 bits of
  xmm6–xmm15 (System V has no callee-saved xmm registers). On Windows, the helpers `save_used_registers`/
  `load_used_registers` in `amd/mod.rs` (called by `amd/{scalar,complex,sse}.rs`) keep xmm6–xmm10 16 bytes
  wide in the spill slots `Stack[6..15]` (slots 0–3 are the callees' home area, 4–5 the complex call
  arguments) and xmm11–xmm15 at `[RBP+48, RBP+128)`. The helpers take the generator's own `ϕ`: `complex.rs`
  maps `Gen(n)` to xmm(n+4), not xmm(n+2), and the wrong map leaves registers unsaved. `save_nonvolatile_regs`
  and, for the fast kernels, `save_nonvolatile_regs_fast` reserve those 80 bytes (`volatile_area_size`); a
  frame without them stores the registers in the caller's frame. The SIMD generators' slots are already
  register-wide. `vzeroupper` (AVX) goes in the epilogues of the AVX generators (`scalar.rs`, `complex.rs`,
  `vector.rs`, `vector_f64x8.rs`), not in the shared `load_nonvolatile_regs(_fast)`, which `sse.rs` (CPUs
  without AVX) also uses. Keep `SPILL_AREA`
  equal on all platforms: `.sjb` files store MIR with absolute stack slots (`__Arg k` is
  `Stack[SPILL_AREA + k]`), and the ARM/RISC-V generators save d8–d15/fs0–fs11 in slots 4–15. A clobbered
  register shows up as corrupted values in the *calling* Rust code, depending on its register allocation, so
  failures move around with unrelated edits; `tests/win64_nonvolatile.rs` calls every kernel kind with
  sentinels in the non-volatile registers and in the caller's frame above the home area.
- **AVX-512 `xmm16`–`xmm31`** need AVX512VL (`Config::use_xmm16_31`), not just AVX512F (`use_simd512`).
- **Non-reproducible machine code**: compressed kernels (`Topology::subs` is a `HashMap`) and kernels calling
  math functions (function addresses, table order) differ from run to run; compare their results or sizes.
- **SIMD vs scalar**: complex SIMD kernels can differ from the scalar kernel in the last bit (different
  formulas); bit-for-bit comparisons use `use_simd=False` or the scalar kernel.
- **Encoding tests** (`rust/{amd,arm,riscv64}/tests.rs`) pin instructions against an external assembler
  (GNU `as`, Keystone, or Capstone-checked encoders). Keep them generated, not hand-edited; record
  intentional deviations as `NOTE:` comments or `#[ignore = "reason"]`.
- **Never run rustfmt on `lib.rs` or a `mod.rs`**: it recurses into every module (several files are not
  rustfmt-clean). Format single leaf files, or check with `rustfmt --check <file>`: `rustfmt.toml` sets
  the crate's edition (2024, since 2.30.0) and keeps the 2021 style (`style_edition`), so that formatted
  files stay as they are. Edition 2024 needs Rust 1.85, the let chains (`if let .. && let ..`) 1.88
  (`rust-version`); `unsafe fn` bodies wrap their unsafe operations in `unsafe {}`
  (`unsafe_op_in_unsafe_fn`), and the C interface is `#[unsafe(no_mangle)]`.
- **Known open defects**: RISC-V `round`/`trunc`/`floor`/`ceiling` go through `fcvt.l.d` (sign of zero lost,
  wrong for |x| ≥ 2^63, ±inf, NaN; to be fixed with Zfa's `fround.d` in the RVA23 backend, not in the
  current one); Cephes' `gamma(±0)` is NaN and its `loggamma` is inaccurate near 1 and 2
  and infinite for subnormal arguments; the two `kernels.rs` coef tests
  are ignored (`direct_arena_identity_output(false)` is not implemented).
- **`Config::default()` reads `symjit.toml`** (or `$SYMJIT_TOML`): inside symjit use `Config::builtin()`
  for a placeholder configuration (an empty `Mir`/`Builder`, a `mem::take`), so that a configuration
  passed by the caller is the only one in effect.
- **The interpreter** (`mir/interpreter.rs`) returns `Result`: recursion runs the program again with the
  `__Arg` slots as its parameters (`MAX_RECURSION` deep, about 600 bytes of stack per call); `LoadArgs`/
  `SaveArgs` (compressed programs) are errors. `evaluate*` of an application without machine code
  (`ty="bytecode"`) interpret (`Application::interpret_rows`).
- **Loaded MIR is validated** (`rust/mir/validate.rs`, `Mir::validate`, called by `from_parts` and
  `read_sjb`): the generators trust the MIR they replay. A new instruction, register kind, label the
  generators define (`GENERATOR_LABELS`, the constant pool's `_const_N_`/`_func_X_`...) or location
  needs its rule there. Registers are bounded by what the generators address (x86-64 xmm31,
  ARM64/RISC-V 32-entry `FMAP`), not the allocator's 14: pacrunner splices hand-written AVX-512
  fragments using xmm16-31, and loads real programs made from `json-complex` (whose MIR defines
  `@complex_root`); its suite is the real-world check. `tests/load_fuzz.rs` (`SYMJIT_LOAD_FUZZ=30000` for a longer run) corrupts
  saved files and recomputes their checksum, and must not panic or abort.
- `python/symjit/pyengine` is the obsolete pure-Python backend, and `ty="amd-sse"` (`amd/sse.rs`) is
  obsolete; don't extend either.
