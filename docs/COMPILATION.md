# How to Compile Symjit from Source?

A quick guide on how to compile *SymJit* from source. In most cases this is not needed: there are binary packages on PyPI and conda-forge (see the [README](../README.md)).

## Prerequisites

1. You need working git, Python (3.10 or newer), and Rust (1.88 or newer) toolchains. The easiest way to install Rust is to use [rustup](https://rustup.rs/) Rust toolchain installer.

2. `pip` installs the other build requirements (setuptools and setuptools-rust) itself.

## Download Symjit

Clone *SymJit* by running

```bash
git clone https://github.com/siravan/symjit
```

## Install Symjit

1. Go to symjit directory (created after cloning).

2. Optionally (but preferably) make a new Python environment. For example,

```bash
python -m venv .symjit
source .symjit/bin/activate
```

3. Compile and install Symjit by running `python -m pip install -e .` from Symjit root directory.

4. Test the installation. For example, try `python examples/test.py`.

An editable install (`-e`) uses the Python files of the source tree, but the Rust library is compiled only by `pip install`: run it again after changing the Rust code.

## The Rust library

To build and test the Rust library without Python, run

```bash
cargo build --release --lib
cargo test --release
```
