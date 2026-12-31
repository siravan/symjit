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

The keyword arguments select what is listed: `body=True`, only the code between the prologue and the
epilogue


## Verifying the machine code

`symjit.verify(f, kernel=None, warnings=True)` checks the compiled kernels (all of them by default) with
symjit's register verifier, a data-flow analysis of the disassembled code between `@body` and `@body_end`. 

```python
from symjit import verify

print(verify(compile_func([x, y], [x + y, x * y])))
```

```
# verify scalar kernel, x86_64: 7 instructions, 0 errors, 0 warnings (no clobber check: compiled without `verify`)
# verify simd kernel, x86_64: 7 instructions, 0 errors, 0 warnings (no clobber check: compiled without `verify`)
```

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
