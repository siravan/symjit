# SymJit Companions

* [symjit-utils](https://github.com/siravan/symjit-utils) is a collection of command-line tools that work on saved functions (`.sjb` files): they compile them to object files, WebAssembly, CUDA PTX, and Metal, and disassemble and inspect them.
* [symjit-wasm](https://github.com/siravan/symjit-wasm) is SymJit reduced to its WebAssembly backend, for running in a browser.
* [SymJit.jl](https://github.com/siravan/SymJit.jl) is a Julia wrapper around SymJit's Rust library and works with Julia [Symbolics](https://docs.sciml.ai/Symbolics/stable/).
* [JitEngine.jl](https://github.com/siravan/JitEngine.jl) is a port of SymJit's code generator to Julia with no binary dependency. Similar to SymJit.jl, it uses Julia [Symbolics](https://docs.sciml.ai/Symbolics/stable/).
* [FuncBuilder](https://github.com/siravan/funcbuilder) provides a more general code generator akin to [llvmlite](https://github.com/numba/llvmlite). It is in the early stages of development.
