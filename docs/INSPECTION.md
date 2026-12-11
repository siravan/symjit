## Code Inspection

To inspect the generated code, you can use either `dump` function of various `Func` callables to write the binary into a file or use `dumps` to return a hex string. The output of `dump` is a flat binary file with no header or other extras that can be disassembled. For example,

```python
from symjit import compile_func
from sympy import symbols

x, y = symbols('x y')
f = compile_func([x, y], [x+y, x*y])
f.dump('test.bin', what='scalar')
```

Passing `what='simd'` dumps the vectorized version of the function and `what='fast'` to dump the fast function. 

On a Linux x64 system, we can invoke `objdump` to disassemble the output as below:

```
objdump -b binary -m i386:x86-64 -M intel -D test.bin
```

Similarly for a riscv system:

```
objdump -b binary -m riscv:rv64 -D test.bin
```

On a MacOS `aarch64` (Apple Silicon), the `-b` option is not available. You need to first use `objcopy` to make
an object file:

```
objcopy -I binary -O elf64-littleaarch64 test.bin test.elf
objdump -D test.bin
```


The output (assuming a Linux x86-64 machine) is

```
0000000000000000 <.data>:
   0:	55                   	push   rbp
   1:	53                   	push   rbx
   2:	48 8b ef             	mov    rbp,rdi
   5:	48 81 ec 88 00 00 00 	sub    rsp,0x88
   c:	c5 fb 10 5d 00       	vmovsd xmm3,QWORD PTR [rbp+0x0]
  11:	c5 fb 10 55 08       	vmovsd xmm2,QWORD PTR [rbp+0x8]
  16:	c5 e3 58 da          	vaddsd xmm3,xmm3,xmm2
  1a:	c5 fb 11 5d 18       	vmovsd QWORD PTR [rbp+0x18],xmm3
  1f:	c5 fb 10 5d 00       	vmovsd xmm3,QWORD PTR [rbp+0x0]
  24:	c5 fb 10 55 08       	vmovsd xmm2,QWORD PTR [rbp+0x8]
  29:	c5 e3 59 da          	vmulsd xmm3,xmm3,xmm2
  2d:	c5 fb 11 5d 20       	vmovsd QWORD PTR [rbp+0x20],xmm3
  32:	c5 f8 77             	vzeroupper
  35:	48 81 c4 88 00 00 00 	add    rsp,0x88
  3c:	5b                   	pop    rbx
  3d:	5d                   	pop    rbp
  3e:	c3                   	ret
```

Note that this is the output from an older version, and the more recent versions have a more complex prologue and epilogue.

The machine code is followed by a data area (the constants and the function table), which a disassembler
decodes as instructions unless it knows where the code ends. From Rust, a compiled kernel
(`Application::compiled`, `compiled_simd` after `prepare_simd`, `compiled_fast` after `prepare_fast`; the
type is `symjit::backend::MachineCode`) has its assembler's labels, `labels()`: (offset, name) pairs
sorted by offset. They hold the code's labels (`@main`, the compress-mode entries `@f_..`, ...), the
constants (`_const_N_`), the function table entries (`_func_op_`, ...) and `@data`, where the data area
starts. The offsets index the bytes `dump` writes (`dumps()` in Rust). A kernel can be compiled for
another architecture (`ty = "arm"`, `"riscv"`, `"amd"`) to inspect its code without running it.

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
its format (`"format": "symjit-application"`, `"format_version": 2`), the symjit version and the library
that wrote it (`producer`, e.g. `"symjit 2.29.5"` or `"symjit-wasm 0.2.1"`); `calls` the kind of each function
the program calls (`"builtin"`, `"sliced"`, `"binary"`, ...), which loading checks against the defined
functions (a missing function, or one of another kind, is an error); `program`
holds the counts (`count_states`, `count_params`, `count_obs`, `count_diffs`, `count_loops`), the
configuration (`config`, every option as set) and the builder's stack size, constants and function
table; `prepared` the kernels to prepare on loading; `mir` the instructions (`code`), the constants
(`consts`) and the labels; `reals` the real locations of a complex function. Every constant is its bit
pattern, `"0x"` and 16 hex digits. The fields are described at the top of `rust/mir/json.rs`.

`symjit.load_json(src)` loads a function back from its JSON: the file `dump(path, what='json')`
writes, or the text `mir_json(sjb, what='json')` returns (`src` is a file name, or the text itself). It
takes `eqs` and `defuns` as `load_func` does and compiles the function the same way. The JSON of a
complex function's complexified MIR (`'json-complex'`) cannot be loaded, as a saved complexified
function cannot.

```python
f.dump('f.json', what='json')
g = symjit.load_json('f.json')      # g(x, y) == f(x, y)
```
