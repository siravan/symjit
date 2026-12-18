# Version 2.31.0

* `promote` (opt_ext 0x1; `promote=True` in Python, `promote` in `symjit.toml` and the JSON options,
  `;promote=true` in `ty`): register promotion by a bridge allocator (`rust/bridge.rs`,
  `BridgeAllocator`) after the greedy one, at any `opt_level`; `opt_level` 3 implies it. It moves stack
  slots into the registers a kernel has free, then coalesces copies (`rust/coalesce.rs`: copy
  coalescing, negation folding, accumulator renaming). It also runs on loaded MIR (`load_json`, `.sjb`),
  so that kernels assembled from compiled fragments get it as compiled code does. The MIR every kernel
  shares (saved, interpreted) is sized for 16 registers on every target; kernels with more registers
  are compiled from copies bridged with theirs, made again on load: the wide MIR (x86-64 the AVX-512
  kernel, 30 registers; AArch64 and RISC-V every kernel, 27) and, at `opt_level` 3, the fast-complex
  scalar kernel's (x86-64 12, AArch64 27 complex registers). Real x86-64 kernels are unchanged at
  `opt_level` 2; large fast-complex kernels have about half the memory moves.
* `dag` (opt_ext 0x2, implies `promote`; `dag=True`): pacrunner's hand compiler as a register
  allocator (`rust/dag.rs`) for straight-line real programs: the program becomes a DAG of values
  (shared subexpressions, negations folded where IEEE gives the same bits, values no output needs
  dropped), scheduled both in Sethi-Ullman post-order and in program order (the shorter code is kept)
  and allocated by next use (Belady). Programs it cannot take (complex, compress mode, calls,
  branches, more than 16384 MIR instructions) go to the bridge allocator. On `examples/composer/dag.py`
  kernels it removes nearly all spills; pacrunner's SIMD fragments are now made with it (handgen
  retired).
* `avx512` (opt_ext 0x4; `ty="amd;avx512=true"`): x86-64 code for a CPU with AVX, FMA and AVX-512F
  on any host, so the AVX-512 kernel and its wide MIR can be made anywhere. The code runs only where
  the CPU has the features (`Config::runs_on_host`); elsewhere calling it panics with a message.
* `dump(path, "json-wide")` and `dump(.., "bytecode-wide")` / `disassemble(f, "bytecode-wide")`: the
  wide MIR of `promote`/`dag` (a "symjit-application" file with `"pool": "wide"`; `from_json` refuses
  it).
* Registers per generator (`Config::addressable_gens`): each generator refuses MIR registers it cannot
  encode (a loaded `Gen(17)` was encoded as xmm3 by the VEX generators); loading accepts what some
  generator encodes (AArch64/RISC-V up to `Gen(26)`).
* Fixes: `exec_vectorized` of Symbolica-convention applications (the default) passed a null memory
  pointer for row 0 (a segfault when a SIMD kernel existed) and the wrong layout for the other rows;
  the MIR peephole `fuse_save3` stored twice when its call-return rule did not match (harmless; none
  remain); ARM SIMD kernels pad to 16 bytes before `@data`.
* Cleanup with `cargo clippy` (Rust 1.99): nested `if`/`if let` collapsed into let chains, which need
  Rust 1.88 (`rust-version = "1.88"` in `Cargo.toml`; 2.30 needed 1.85), and smaller fixes; two
  `#[ignore]`d functions in `tests/` became ignored tests (they had no `#[test]`). No change to the code
  generated.

# Version 2.30.0

* A disassembler for symjit's machine code (`rust/disasm/`, cargo feature `disasm`, on in the PyPI
  wheels; it was symjit-utils' `sjb2asm`): `Application::disassemble(kernel, &DisassemblerOptions)` and
  `dump(name, "asm-<kernel>[;options]" | "listing-<kernel>[;options]")` (kernel `scalar`, `simd` or
  `fast`) give a kernel of x86-64, AArch64 or RISC-V as assembler input that GNU `as` assembles back to
  the same bytes, or as a listing with offsets and bytes; labels, label references and constants are
  named. `DisassemblerOptions` (builder methods, or `parse("asm;body;data=0")`): `asm`; `body`, only the
  code between the prologue and the epilogue (an error if it jumps outside itself); `code`/`data`, the
  code or the data area alone; `exact` (off: no `{load}`/`{disp8}`/`.insn`, for code whose operands are
  rewritten); `comments`; `code_prefix`/`data_prefix`, the labels' prefixes. In Python, `disassemble(f,
  kernel, asm=False, body=False, ...)` and `disassembly(...)` take the same options and use symjit's
  disassembler alone: objdump and capstone are no longer used, and the `tool` and `show_data` arguments
  are gone. The generators label the body: `MachineCode::labels` has `@body` and `@body_end` (no bytes;
  the code is unchanged). `docs/INSPECTION.md` describes the listing. The decoders' tests are generated
  from the encoders' (`rust/disasm/gen_tests.py`); `tests/disasm.rs` assembles the listings of 34
  kernels back to their bytes. Without the feature symjit is unchanged (the decoders only read finished
  code); with it the Linux x86-64 library grows by about 160 kB (2.70 → 2.85 MB stripped).
* The f32 kernels in the disassembler: `disassemble("scalar-f32" | "simd-f32", ..)` and
  `dump(.., "asm-simd-f32")` (Python: `disassemble(f, "simd-f32")`) list the f32 twin that
  `downgrade_f32` makes, with the f64 kernel's labels and the constants as floats; the AArch64 and
  RISC-V decoders read the single-precision forms. `downgrade_f32` rewrites the application's
  machine code by the application's architecture, not the host's (`ty = "arm"` on x86-64). The x86-64
  decoder reads the AVX-512 single-precision forms `downgrade_f32` writes (`vpmovd2m`, `vpmovm2d`,
  `vrndscaleps`, `vrndscaless`; an AVX-512 f32 kernel with an `ifelse` could not be listed before); its
  tests include the f32 side of every pair in `rust/amd/downgrade.rs`.
* Rust edition 2024 (building symjit needs Rust 1.85 or newer): the C interface's functions are
  `#[unsafe(no_mangle)]`, `extern` blocks `unsafe extern`, and the unsafe operations in `unsafe fn`s
  (the trampolines of user functions in `rust/defuns.rs`) have their own `unsafe` blocks. `rustfmt.toml`
  keeps the 2021 formatting style. The code is otherwise unchanged.
* The cargo feature `selinux-fix` is removed (memmap2's anonymous maps instead of the page allocator,
  from Cranelift's `memory.rs`): it was never enabled and had not built for a long time.

# Version 2.29.7

* Complex `expm1` and `log1p` (`cplx_expm1`, `cplx_log1p`): a complex program calling them failed to
  compile ("op_code cplx_expm1 is not found"). They are accurate for small |z| (re expm1 =
  expm1(x) cos y - 2 sin²(y/2); re log1p = log1p(x (2 + x) + y²) / 2), within 2·2^-52 of mpmath in
  `python/tests/test_complex_expm1_log1p.py`. `docs/FUNCTIONS.md` lists the functions that stay real only.

# Version 2.29.6

* New example `examples/ionic/ionic.py` (in `legacy.sh`, real and complex): three cardiac cell models of
  the ion project (8, 17 and 48 states), saved as `.sjb` and JSON, loaded and checked on their
  validation points against an independent reference.
* `python/tests/test_legacy.py` runs the examples with UTF-8 output: on Windows before Python 3.15 an
  example printing non-ASCII text (`run_mre_gl15.py`'s μ) failed with a `UnicodeEncodeError`, which
  stopped 2.29.5's wheels from reaching PyPI.

# Version 2.29.5

* `Composer` constants of any magnitude: a constant was written as its exact fraction and read in i128,
  which wrapped around outside about 1e-20 .. 1e38 (1e-28 became inf, 3e38 a wrong number), and NaN
  or ±inf raised a `ValueError`. Such constants are now written in float notation, which the parser
  reads (`1e-28`, `1e999` for inf, `nan`); a fraction whose parts overflow i128 (e.g. a large Symbolica
  rational) is read as the quotient of its correctly rounded parts instead of wrapping around.
* Common-subexpression elimination (`cse`, on by default and in Symbolica) merged two-argument calls
  (`power`, `atan2`, ...) with swapped or equal arguments: `f(y, x)` could return `f(x, y)` and
  `f(y, y)` return `f(x, x)`, depending on the variables' names (`[x^b, b^x, x^x, b^b]` at (2, 3) gave
  `[8, 8, 4, 4]`). The call cache's key combined the argument hashes as `h(l) ^ (h(r) + 1)`; a call is
  not commutative, and its key now hashes the arguments in order (`Node::hash_call`).
* User functions shadow the built-in functions of the same name (`erf`, `gamma`, `tan`, `power`, ...):
  a call reaches the user's function through every route (`Composer::append_fun`,
  `append_external_fun`, Symbolica's `fun` and `external_fun`, symjit's own `power` and `cbrt`
  rewrites). Before, the built-in function was compiled instead, a sliced function under a built-in
  name was called with the wrong arguments, and `add_sliced_func` refused the name ("cannot redefine
  function"). Operators (`abs`, `floor`, `min`, ...) cannot be redefined: `add_sliced_func` refuses their
  names, and calling a user function named like one is an error.
* A plain user function (`add_unary`, `add_binary`) called through the `Composer` under a name that is
  not a built-in function (nor `composer_*`) received the call's number and argument count instead of
  its arguments.
* `log` through the Rust `Composer` (`append_fun`, `append_external_fun`) is the natural logarithm in
  real programs too, as in complex ones and in Symbolica's instruction text (it was the decimal one in
  real programs); `log10` is the decimal logarithm (new, also complex). In SymPy and CellML models a real `log` stays decimal.
  Python's `Composer.log10` and `Expr::log10` use `log10`: `Composer.log10` returned the natural
  logarithm, and a complex `Expr::log10` too.
* Symbolica's instruction text: unquoted names may contain underscores (`my_fun`).
* Saved applications (`.sjb` version 5, "symjit-application" JSON format 2) record the library that
  wrote them (`Application::PRODUCER`, e.g. `symjit 2.29.5`; the WebAssembly library writes
  `symjit-wasm ...`) and the kind of every function they call (`builtin`, `unary`, `binary`, `sliced`,
  `applet`, ...). `Application::load` and `from_json` check the calls against the configuration's
  functions: a function that is not defined, or defined as another kind (a sliced function takes its
  arguments in memory, a plain one in registers), or a user function where the program was compiled
  with symjit's own, is an error naming the function and the library that wrote the file. Before, such
  a file loaded and computed wrong values (e.g. a native save calling Symbolica's functions, loaded by
  the WebAssembly library), and an undefined function panicked. Version 4 files are checked for
  undefined functions; a version above 5 is refused ("written by a newer symjit"; before, any version
  from 3 was read). `Application::sjb_producer` reads a file's version and producer.
* `Config::opt_ext`: a second option bitmap of 64 bits, for options to come (the 32 bits of `opt` are
  all used; none is defined yet). Saved in `.sjb` files from version 5 and as `opt_ext` in the JSON
  and TOML options (written when not 0); older files load with 0.
* Symbolica's instruction text (`Compiler::translate`): truncated text is an error instead of a panic
  ("unexpected EOF", `Option::unwrap`); a constant that is not a number (e.g. quoted, `'1'`) is an
  error instead of being skipped, which shifted the constants after it; an empty constant list no
  longer holds a constant 0; a constant index past the constants (both translators) is an error
  instead of a panic. `num_params` (`set_num_params`, Python's `compile_evaluator(.., num_params=1)`)
  stays the least number of parameters: a program using more compiles, with room for all of them.
* `ty = "bytecode"`: `evaluate`, `evaluate_single` and `evaluate_matrix` (Symbolica evaluators,
  `compile_evaluator` and `compile_composer` in Python) run the interpreter; before, they ran machine
  code only and left the outputs as they were (zeros in Python). The interpreter runs recursive
  functions (`add_self`; before: a panic), up to `MAX_RECURSION` (1024) calls deep, and applets; a
  program it cannot run (compressed, an undefined function, too deep) gives NaN (`interpret`,
  `evaluate`) or an error (`Application::try_interpret`, new) instead of a panic.
* `Config::set_defuns` a second time adds the functions (a name defined again replaces the earlier
  function) instead of panicking. A cloned `Defuns` no longer frees its sliced functions' closures
  twice (`Defuns::boxes` holds `Arc<RawBox>`).
* The real `arg` is the phase of a real number, 0 or π (`atan2(0, x)`; NaN for NaN), instead of always 0.
* A configuration passed by the caller is the only one in effect: symjit's empty MIRs and builders,
  version-3 loads and the C interface's loads take `Config::builtin()` (new: the built-in defaults)
  instead of `Config::default()`, which reads `$SYMJIT_TOML` or `./symjit.toml` (every `Composer`
  compile read it, and could print a warning). `Config::default()` still reads the file, and warns
  about an unreadable one once.
* `Application::load` (and `load_json`, `from_json`, `read_sjb`) checks what it loads instead of
  trusting it: a corrupt or hand-made file is an error. Before, of 600 randomly corrupted files 60
  panicked (an undefined label or function, a static register, ...) and 40 aborted the process
  (a corrupt count allocated tens of gigabytes), and an undecodable MIR instruction silently cut the
  program short. `.sjb` version 5 files hold the length of their body and end with an FNV-1a checksum,
  checked before anything is parsed. The MIR is decoded strictly, and `Mir::validate` checks it
  against its program before compiling: registers, locations inside the memory, stack and
  parameters, constants, labels (defined once, not one of the generators'), functions and
  subroutines, argument counts; `Config::check_loaded` bounds the loaded stack limit and argument
  count. A JSON MIR the binary MIR cannot hold exactly (e.g. `Gen(64)`) is an error. Registers are
  checked against what the generators address (x86-64 up to xmm31, ARM64 and RISC-V 32), not
  symjit's allocator: hand-made MIR such as pacrunner's AVX-512 kernels uses more.
* ARM64 code generation: a pair of values at an odd slot (paired `ldp`/`stp` loads and stores) and
  a stack frame of 16 MB or more no longer panic (two single instructions; several `sub`s).
* The bytecode interpreter has every register the MIR can encode (`Gen(0)` to `Gen(63)`); it had
  16, and a program using more (hand-made MIR) panicked.
* Huge code pages (`huge`): when the kernel cannot provide them, the code goes to standard pages
  instead of panicking.

# Version 2.29.4

* The indirect translator (`direct = false`, the default of `compile_evaluator`) trims the arguments of
  calls through memory (sliced user functions), branch conditions and the operand pair of two-argument
  calls (`powf`): long sums there were refused ("the expression is too large (not enough scratch
  registers)"), and a function call in them was refused ("unary operator ... is not recognized") (#47).
* The indirect translator refuses a program that writes a slot in both branches of an if/else and reads
  it after them without a `join` (or an output written so), which compiled and returned wrong values;
  the direct translator computes such programs (#48).

# Version 2.29.3

* Linux: machine code on huge pages (`huge` option) is released through `hugepage_rs` (`munmap`)
  instead of the global allocator; in 2.29.2 dropping it could crash or corrupt the heap (#45, #46).

# Version 2.29.2

* aarch64: constants are loaded through a base register (`x25`).
* aarch64 and riscv64: a subroutine (compress-mode funclet) that calls another one no longer loops
  forever.
* Fixing `Temp` register clobbering in aarch64 SIMD kernels.
* Generating f32 kernels: adding `Application::downgrade_f32(F32Kernel::Scalar | F32Kernel::Simd)` and
  `dump(.., "scalar-f32" | "simd-f32")`.
* x86-64: a call to a compress-mode subroutine with fewer arguments than the subroutine takes (none
  at all) no longer panics.
* Freeing the pages of compiled machine code when their last owner drops (#43); on aarch64 the
  instruction cache is flushed for code written to reused pages.

# Version 2.29.1

* PyPI wheels for every Python ≥ 3.10: one `py3-none-<platform>` wheel per platform (Linux x86-64 and
  aarch64, Windows x86-64, macOS arm64 and x86-64), built and tested by CI. The wheels declare their
  dependencies (numpy, sympy) and `requires-python`.
* Fixing real user functions (`defuns`) in complex kernels.

# Version 2.29.0

* MIR export to and import from JSON: `dump(path, what="json")` and `save_json/load_json`.

# Version 2.28.4

* Adding `Application.complexify`.

# Version 2.28.3

* Fixing complex SIMD kernels (registre overwrite).
* Fixing CSE with conditionals in `simd_branch = true`.

# Version 2.28.2

* Adding explicit `ultra` option.
* `sign` is supported (`Expr::sign`): 1, -1, 0 (for +-0) or NaN; `z / |z|` for complex.
* `And`/`Or`/`Xor` with more than two operands.
* Fixing `Piecewise`, when last condition is not `True`.

# Version 2.28.1

* `.sjb` files version 3 (2.22-2.26) can be read.
* x86-64: the AVX code is chosen only on CPUs that also have FMA3 (#24).
* `Config::default`: an unreadable or malformed `symjit.toml` is reported and ignored (#25).
* `Application::save` writes the same bytes for the same program (#26).
* `Expr::si`/`ci`/`shi`/`chi` emit the function names symjit knows (`Si`, `Ci`, `Shi`, `Chi`).

# Version 2.28.0

* Code cleanup and testing.
* Bug fixes: RISC-V calls with 2048 arguments, `Expr::si`/`ci`/`shi`/`chi`, complex loops with complex
  conditions, SSE complex arithmetic.
* Vectorized calls of JSON ODE models raise an error (they corrupted the stack).

# Version 2.27.4

* Stable math. `Config.set_stable_math` is added.

# Version 2.27.3

* Adding `Config.set_num_args`.

# Version 2.27.2

* backporting bug fixes from the dev branch.

# Version 2.27.1

* Repo re-organization with moving tests from `symjit-crate`.
* Backporting recursive CSE and async mode (co-routines for single-threaded vectorized kernels).
* Various tests and examples (domino folder).

# Version 2.27.0

* The number of arguments of an inner/external function call is configurable (`num_args`
  option).
* Support for Symbolica v3 evaluators.
* New `libm` cargo feature: complex trigonometric and hyperbolic functions use the C library.
* aarch64: `fcmla` is used for complex multiplication whenever the CPU supports FCMA..
* Fixing recursive calls.

# Version 2.26.2

* Raising the function call argument limit to 1024 with the `symbolica` feature.
* Fixes for bugs found by fuzzing.

# Version 2.26.1

* Recursive calls: a `defuns` entry set to `None` calls the function being compiled.
* Querying the library version (`"version"`).

# Version 2.25.0

* Adding inner functions and compression modes to riscv and aarch64.
* Binary release for Linux arch64 (Raspberry Pi) and riscv64.
* Alias for `conj` and `imag`.

# Version 2.24.1

* Fixing compression mode in Windows. 

# Version 2.24.0

* Inner function calls (`add_applet`).
* Adding type hints to `compile_*` functions.

# Version 2.23.0

* New compression mode (`compress = True`).
* Ultramode (`compress = True` and `opt_level = 3`).

# Version 2.22.1

* `IndirectTranslator` cache changed to `Vec`.
* Trimming binary operators is symmetrical. 

# Version 2.22.0

* Modified kernel prologue/epilogue.
* `IndirectTranslator` changed from `Expr` output to `Node` output.
* `Operation` added.
* Arena infrastructure. 

# Version 2.21.0

* New stable release.
* `set_option` signature changed.

# Version 2.20.4

* aarch64 paired load/save improved.

# Version 2.20.3

* Stack limit added.

# Version 2.20.2

* `load/save_registers` updated for 32-reg allocations.

# Version 2.20.1

* Peephone fuse_recip3 bug fixed.
* `fuse_sincos` removed.

# Version 2.20.0

* AVX512 f64x8 added.
* x64 backend updated.

# Version 2.19.2

* Real log/ln bug fixed.
* Deprecation warnings added.
* Risc V branch bug fixed.

# Version 2.19.0

* Composer interface added.
* Documentation improvement.

# Version 2.18.0

* `parallel_mul` option added.
* Improved peephole optimization.

# Version 2.17.3

* `huge` option to use 2 MB pages added.
* `compress` mode added.
* Bug fixes to arm64 code generator.

# Version 2.17.0

* Using SIMD instructions for scalar complex functions.

# Version 2.16.0

* Code cleanup and infra-structure for MIR save/load.

# Version 2.15.3

* Vectorized complex load/save.
* Optimized complex multiplication and division (permissive mode).

# Version 2.15.2

* Direct translation from Symbolica.

# Version 2.15.1

* Fused load/math operations (both constant and memory access) are implemented.
* Debugging complex codegen.

# Version 2.15.0

* Code refactoring to better support multi-threading through `Applet`.
* `Pool` is removed as `opt_level = 2` is the default.

# Version 2.14.*

* Improved inter-operability with Symbolica, especially adding external functions.
* Addition of `Applet`.

# Version 2.13.5

* `symjit-crate` Symbolica dependency is removed.
* `Complex` is re-exported.

# Version 2.14.4

* Parser complex constants parsing is fixed.

# Version 2.13.3

* `get_instructions` parser added.
* Complex logical/boolean instructions changed to real only.

# Version 2.13.2

* `Bridge` encoder bugs fixed.

# Version 2.13.1

* `order=fortran` added to `compile_evaluator`.
* Matrix uses fat pointers now.

# Version 2.12.3

* Mixed complex-real computation to align with Symbolica 1.3.
* Symbolica Python interface improvements. 

# Version 2.12.0

* `Compiler` modified to access the output of Symbolica `export_instructions`.
* `Translator` object implements a two-pass translation of `export_instructions` outputs. 
* Adding `compile_evaluator` to the Python interface.
* Symbolica interface supports SIMD (`Application.evaluate*` functions). 
* `opt_level` default increased to 2.

# Version 2.11.0

* Adding support for complex numbers.
* Adding `dtype` to `compile` functions.
* Removing explicit independent variable.
* Fixing and consolidation stack frames between regular and fast functions.

# Version 2.10.0

* Adding support for NEON instructions on aarch64 (128-bit f64x2).
* Adding hidden observables (named observables prefixed with `__`).
* `compile_json` accepts regular functions in addition to ODE systems.
* `sanitize` switch is deprecated.

# Version 2.9.3

* Adding support for aarch64 code segments > 1 MB (aarch64 adrp instruction).

# Version 2.9.2

* Can support >2^16 variables on aarch64.
* Code-factoring, especially separating `Expr`.
* Symbolica support added to both Python and Rust. 
* Memory leak for normal compiled code fixed (fast functions still intentionally leak memory).

# Version 2.8.0

* Explicit looping constructs `Sum` and `Product` implemented.
* `defuns` keyword added, allowing for calling Python and other Symjit functions.
* Better testing (runtests.py).

# Version 2.7.1

* An `IfElse` level-2 bug fixed.

# Version 2.7.0

* RISC-V machine code is supported (64-bit only).
* `IfElse` explicitely supported in the low-level code genetators.
* Improvement in register usage in the Arm64 backend.
* A bug in Windows fast-func fixed.

# Version 2.6.0

* `flush()` removed and replaced with `used_registers` in the preamble code.
* Alignment fixed before writing constants.
* Level-2 optimization with improved graph coloring algorithm added.
* `opt_level` argument added to compile functions.

# Version 2.5.1

* Sympy constants accepted (is_number).
* RISC-V compilation (bytecode only).

# Version 2.5.0

* New Intemediate-Representation (MIR).
* Peephole optimization on MIR.
* Optional fused-mul-add instructions (fastmath option).
* Adding `apply` function to Python `Func`.
* Adding callable functions to Python `Func`.

# Version 2.4.2

* Large stack frame support in x64 (chkstk functionality).
* Debug mode fixed.

# Version 2.4.1

* Arm64 (aarch64) large stack frame.
* Consolidated tests suite (plots.py).
* New intrinsic operators (Min, Max, Heaviside).
* Switch to spec_math::cephes64 and addition of new numerical functions (erf, gamma, ...).

# Version 2.4 Release Note

* Common-subexpression elimination (keywork `cse`) implementede.
* Reg and Block classes added.
* Examples and tests updated.
* F32 support added to low-level codegen (not exposed to the API yet).

# Version 2.3 Release Note

* Multi-threading support added (keywork `use_threads`).
* Runnable class extensively rewritten to support parallelization.

# Version 2.2 Release Note

* Matrix class added to support parallelization.

# Version 2.1 Release Note

* Precise transcendental functions (expm1, log1p, exp2, and log2) added.
* Sub-expression rewriting rules.
* Debug mode added.
* A subtle bug in arm code generator fixed.

# Version 2.0 Release Note

* The rust backend is extensively updated. Specially, a new register allocator improves register use.
* The new backend uses a tree-based Intemediate Representation instead of the three-address form in version 1.
* The default instruction set on AMD64 systems is AVX instead of SSE2 (SSE2 can still be generated if needed).
* Improved and unified stack frame structure. The stack frame size is significantly reduced compared to version 1.
* Fast functions (exposed rust function pointers) are introduced to reduce function call overhead of small functions.
* Rounding functions `floor` and `ceil` are added.
* Special fast code generation for exponentiation to an integer power (e.g., `x**100`).
* Special fast code generation for modular exponentiation (e.g., `x**100 % 65537`).
* Less overhead in calling standard transcendental functions.
* Fixing a bug in comparison operators (swaping the meaning of strict vs non-strict comparisons).
* Addition of extensive testing examples.
