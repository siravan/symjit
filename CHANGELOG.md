# Version 2.32.0

* `inline_math` option added (off by default): the SIMD kernels compute `exp`, `log`, `log10`, `sin`,
  `cos`, `tan`, `cot`, `sec`, `csc`, `sinh`, `cosh`, `tanh`, `coth`, `sech`, `csch`, `atan` and `atanh`
  themselves, on all lanes at once, instead of calling the C library for each. It works in real and
  complex programs; in complex ones, calls with real arguments take the faster real functions. It
  needs AVX and FMA, or ARM64.
* `inline_math_all` option added (off by default, mainly for testing): the same in every kernel and the
  bytecode interpreter.
* New example `examples/identities.py` (in `legacy.sh`): identities between transcendental functions.
* The functions are stored as MIR (`rust/libm/`), the same for every target.
* `dag` makes better use of NEON's fused operations.
* The register verifier checks that a leaf funclet calls nothing.
* x86-64: calls of complex functions, built-in or added with `Defuns::add_sliced_func`, from the
  `fast_complex` scalar kernel no longer stall when reading the result (about 1.5 times as fast in
  programs with many calls).
* `stable_math`: a finite complex number divided by an infinite one is 0 instead of NaN, e.g. `1/cosh(z)` where
  `cosh(z)` overflows.
* Fixed: the complex `exp`, `sinh` and `cosh` of large real numbers had a NaN imaginary part instead of 0.
* Fixed: Symbolica 3's function names with a namespace (`symbolica::csch`) are accepted from its Python
  interface.

# Version 2.31.2

* Conditional selects take their condition in a register instead of a stack slot (a new MIR instruction,
  `Select`).
* Common-subexpression elimination shares selects and the expressions containing them.
* `min` and `max` are MIR instructions with one rule on every target: `min(a, b) = a < b ? a : b`.
* `.sjb` version is bumped to 6 and JSON format to 3.
* Fixed: `andnot` had its operands swapped in the aarch64 generators (no front end uses it).
* No more wheels for Intel Macs (macOS x86-64): `pip` builds symjit from source there, which needs Rust.

# Version 2.31.1

* `promote` works in compress mode; for this, the complexified scalar kernels pass complex funclet
  arguments as register pairs, like the SIMD kernels.
* `ultra` is used by every x86-64 kernel and the NEON SIMD kernel, and ignored by the AArch64 scalar
  and fast-complex kernels.
* aarch64: funclet calls from the main body are bare `bl`s.
* An application's MIRs are held in one place (a `MirLibrary`).

# Version 2.31.0

* `promote` and `dag` options added.
* A register verifier is implemented to test the correctness of the generated kernels.
* Exponent-field operations (`UniOp::Pow2i`, `GetExp`, `GetMant`) added to facilitate implementing
  inlined SIMD math operations.

# Version 2.30.0

* A disassembler for symjit's machine code (`rust/disasm/`) implemented..
* The f32 kernels in the disassembler.
* Rust edition 2024 (building symjit needs Rust 1.85 or newer).
* The cargo feature `selinux-fix` is removed.

# Version 2.29.7

* Complex `expm1` and `log1p` added.

# Version 2.29.6

* New example `examples/ionic/ionic.py` (in `legacy.sh`).

# Version 2.29.5

* `Composer` constants of any magnitude.
* Common-subexpression elimination bug fixed (hash-clash).
* User functions shadow the built-in functions of the same name.
* Redefining the meaning of `log`. It is now the natural logarithm in real programs for 
  `Composer` programs.
* Bump to `.sjb` version 5 and "symjit-application" JSON format 2.
* `Config::opt_ext` added for space for 64 new bit options.
* `ty = "bytecode" runs the interpreter.
* The bytecode interpreter has every register the MIR can encode.
* Huge code pages (`huge`): when the kernel cannot provide them, the code goes to standard pages
  instead of panicking.

# Version 2.29.4

* Fixes to the indirect translator.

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
