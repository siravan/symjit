use super::runnable::CompilerType;
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::code::{Func, VirtualTable};
use super::defuns::Defuns;
use super::operation::Operation;
use super::symbol::Loc;
use super::utils::Storage;

pub const USE_SIMD: u32 = 0x0000_0001;
pub const USE_THREADS: u32 = 0x0000_0002;
pub const CSE: u32 = 0x0000_0004;
pub const FASTMATH: u32 = 0x0000_0008;

pub const ENABLE_SIMD512: u32 = 0x0000_0010;
pub const COMPLEX: u32 = 0x0000_0020;
pub const SYMBOLICA: u32 = 0x0000_0040;
pub const SIMD_BRANCH: u32 = 0x0000_0080;

pub const OPT_LEVEL_MASK: u32 = 0x0000_0f00;
pub const OPT_LEVEL_SHIFT: usize = 8;

pub const COMPACT: u32 = 0x0000_1000;
pub const COMPRESS: u32 = 0x0000_2000;
pub const DIRECT: u32 = 0x0000_4000;
pub const FAST_COMPLEX: u32 = 0x0000_8000;

pub const DEBUG_BYTECODE: u32 = 0x0001_0000;
pub const DEBUG_SCALAR: u32 = 0x0002_0000;
pub const DEBUG_SIMD: u32 = 0x0004_0000;
pub const DEBUG_STATS: u32 = 0x0008_0000;

pub const HUGE: u32 = 0x0010_0000;
pub const PARALLEL_MUL: u32 = 0x0020_0000;
pub const DIRECT_ARENA: u32 = 0x0040_0000;
pub const DIRECT_ARENA_IDENTITY_OUTPUT: u32 = 0x0080_0000;

pub const DEBUG_LOCK: u32 = 0x0100_0000;
pub const DIRECT_ARENA_OPERATION_MASK: u32 = 0x0600_0000;
pub const DIRECT_ARENA_OPERATION_SHIFT: usize = 25;

pub const DEBUG_TOPOLOGY: u32 = 0x1000_0000;
pub const DEBUG_INSTRUCTIONS: u32 = 0x2000_0000;
pub const COROUTINES: u32 = 0x4000_0000;
/// Range-safe complex division, abs, sqrt and negative integer powers (see `Config::stable_math`).
pub const STABLE_MATH: u32 = 0x0800_0000;
/// Calls subroutines through their `_ultra` entries (see `Config::ultra`).
pub const ULTRA: u32 = 0x8000_0000;

// the extended options (`Config::opt_ext`)
/// Register promotion: the bridge allocator (`rust/bridge.rs`) moves stack slots and read-only
/// inputs to free registers (see `Config::promote`).
pub const PROMOTE: u64 = 0x0000_0001;
/// the `dag` register allocator (`crate::dag`) for `promote`'s register pass; implies `promote`
pub const DAG: u64 = 0x0000_0002;
/// x86-64 code for a CPU with AVX, FMA and AVX-512F, whatever the host's (see `Config::avx512`)
pub const AVX512: u64 = 0x0000_0004;
/// verifies every kernel compiled (`crate::disasm::verify`; needs the cargo feature `disasm`):
/// a kernel with errors fails the compilation (see `Config::verify`)
pub const VERIFY: u64 = 0x0000_0008;
/// math functions (`exp`, `sin`, ...) computed in the SIMD kernel (see `Config::inline_math`)
pub const INLINE_MATH: u64 = 0x0000_0010;
/// ... in every kernel and the interpreter; implies `INLINE_MATH` (see `Config::inline_math_all`)
pub const INLINE_MATH_ALL: u64 = 0x0000_0020;

pub const SPILL_AREA: usize = 16;
pub const ABI_AREA: usize = SPILL_AREA;
pub const SLICE_CAP: usize = 2048;

// LoadArgs/SaveArgs encode the count in six bits; the high bits are flags.
// This limit is separate from the external-function argument capacity.
pub const COMPRESSED_ARGS_CAP: usize = 64;

pub const DEFAULT_STACK_LIMIT: usize = 1 << 20;

#[derive(Clone)]
pub struct Config {
    pub opt: u32,
    /// The extended options: a second option bitmap, 64 bits, for options added after the 32 bits
    /// of `opt` ran out (2.29.5; none is defined yet). Saved in `.sjb` files from version 5 and in
    /// the JSON configuration (`opt_ext`); 0 when loading older files.
    pub opt_ext: u64,
    pub ty: CompilerType,
    pub df: Option<Arc<Defuns>>,
    pub stack: usize,
    pub args: u32,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ConfigToml {
    ty: String,
    options: Options,
    debug: DebugOptions,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Options {
    use_simd: bool,
    enable_simd512: bool,
    use_threads: bool,
    cse: bool,
    fastmath: bool,
    complex: bool,
    symbolica: bool,
    simd_branch: bool,
    compact: bool,
    compress: bool,
    direct: bool,
    fast_complex: bool,
    huge: bool,
    parallel_mul: bool,
    direct_arena: bool,
    direct_arena_identity_output: bool,
    opt_level: u8,
    stack_limit: usize,
    num_args: u32,
    coroutines: bool,
    stable_math: bool,
    ultra: bool,
    /// the direct arena's destination operation (two bits: 0 to 3)
    direct_arena_operation: u8,
    /// register promotion (`PROMOTE` in `opt_ext`), written when set
    #[serde(skip_serializing_if = "is_false")]
    promote: bool,
    /// the register verifier (`VERIFY` in `opt_ext`), written when set
    #[serde(skip_serializing_if = "is_false")]
    verify: bool,
    /// the inlined math functions (`INLINE_MATH`, `INLINE_MATH_ALL` in `opt_ext`), written when set
    #[serde(skip_serializing_if = "is_false")]
    inline_math: bool,
    #[serde(skip_serializing_if = "is_false")]
    inline_math_all: bool,
    /// the extended option bits (`Config::opt_ext`), written when not 0
    #[serde(skip_serializing_if = "is_zero")]
    opt_ext: u64,
}

fn is_zero(x: &u64) -> bool {
    *x == 0
}

fn is_false(x: &bool) -> bool {
    !*x
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DebugOptions {
    bytecode: bool,
    scalar: bool,
    simd: bool,
    stats: bool,
    topology: bool,
    lock: bool,
    instructions: bool,
}

/// A kind of machine code symjit generates from one MIR: the scalar kernel, the fast function, and
/// the SIMD kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generated {
    Scalar,
    Fast,
    SimdF64x2,
    SimdF64x4,
    SimdF64x8,
}

#[derive(Debug)]
pub enum KernelType {
    ColumnFirst(bool),
    RowFirst,
}

impl std::fmt::Debug for Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Config {{")?;

        if self.use_simd() {
            write!(f, "simd, ")?;
        }
        if self.use_simd512() {
            write!(f, "simd512, ")?;
        }
        if self.use_threads() {
            write!(f, "threads, ")?;
        }
        if self.cse() {
            write!(f, "cse, ")?;
        }
        if self.fastmath() {
            write!(f, "fastmath, ")?;
        }
        if self.is_complex() {
            write!(f, "complex, ")?;
        }
        if self.symbolica() {
            write!(f, "symbolica, ")?;
        }
        if self.simd_branch() {
            write!(f, "simd_branch, ")?;
        }
        if self.compact() {
            write!(f, "compact, ")?;
        }
        if self.compress() {
            write!(f, "compress, ")?;
        }
        if self.direct() {
            write!(f, "direct, ")?;
        }
        if self.fast_complex() {
            write!(f, "fast_complex, ")?;
        }
        if self.huge() {
            write!(f, "huge, ")?;
        }
        if self.parallel_mul() {
            write!(f, "parallel_mul, ")?;
        }
        if self.coroutines() {
            write!(f, "coroutines, ")?;
        }
        if self.stable_math() {
            write!(f, "stable_math, ")?;
        }
        if self.ultra() {
            write!(f, "ultra, ")?;
        }
        if self.promote() {
            write!(f, "promote, ")?;
        }
        if self.debug_bytecode() {
            write!(f, "debug_bytecode, ")?;
        }
        if self.debug_scalar() {
            write!(f, "debug_scalar, ")?;
        }
        if self.debug_simd() {
            write!(f, "debug_simd, ")?;
        }
        if self.debug_stats() {
            write!(f, "debug_stats, ")?;
        }
        if self.debug_topology() {
            write!(f, "debug_topology, ")?;
        }
        if self.debug_instructions() {
            write!(f, "debug_instructions, ")?;
        }
        if self.debug_lock() {
            write!(f, "debug_lock, ")?;
        }

        if self.opt_ext != 0 {
            write!(f, "opt_ext = {:#x}, ", self.opt_ext)?;
        }

        write!(
            f,
            "opt_level = {}, stack limit = {}, num_args = {}",
            self.opt_level(),
            self.stack_limit(),
            self.num_args()
        )
    }
}

impl Config {
    const MAGIC: usize = 0x802c3c77c7422e70;

    pub fn new(ty: CompilerType, opt: u32) -> Result<Config> {
        Ok(Config {
            opt,
            opt_ext: 0,
            ty,
            df: None,
            stack: DEFAULT_STACK_LIMIT,
            args: COMPRESSED_ARGS_CAP as u32,
        })
    }

    pub fn from_name(ty: &str, opt: u32) -> Result<Config> {
        // `ty` may carry numeric options after the type, applied with `set_option`
        if let Some((ty, options)) = ty.split_once(';') {
            let mut config = Self::from_name(ty, opt)?;
            for item in options.split(';').filter(|s| !s.trim().is_empty()) {
                let (key, val) = item
                    .split_once('=')
                    .ok_or_else(|| anyhow!("invalid option `{}` (expected key=value)", item))?;
                config.set_option(key.trim(), val.trim())?;
            }
            return Ok(config);
        }

        let ty = match ty {
            "bytecode" => CompilerType::ByteCode,
            "arm" => CompilerType::Arm,
            "riscv" => CompilerType::RiscV,
            "amd" => CompilerType::Amd,
            "amd-avx" => CompilerType::AmdAVX,
            "amd-sse" => CompilerType::AmdSSE,
            "native" => CompilerType::Native,
            "debug" => CompilerType::Debug,
            _ => {
                if ty.ends_with(".toml") {
                    return Self::from_toml(ty, opt);
                } else {
                    return Err(anyhow!("invalid ty"));
                }
            }
        };
        Self::new(ty, opt)
    }

    pub fn from_toml(path: &str, mut opt: u32) -> Result<Config> {
        let toml = std::fs::read_to_string(path)?;
        let c: ConfigToml = toml::from_str(&toml)?;

        opt &= COMPLEX | SYMBOLICA;
        let mut config = Self::from_name(&c.ty, opt)?;

        config.set_simd(c.options.use_simd);
        config.enable_simd512(c.options.enable_simd512);
        config.set_threads(c.options.use_threads);
        config.set_cse(c.options.cse);
        config.set_fastmath(c.options.fastmath);
        config.set_complex(c.options.complex | config.is_complex());
        config.set_symbolica(c.options.symbolica | config.symbolica());
        config.set_simd_branch(c.options.simd_branch);
        config.set_compact(c.options.compact);
        config.set_compress(c.options.compress);
        config.set_direct(c.options.direct);
        config.set_fast_complex(c.options.fast_complex);
        config.set_huge(c.options.huge);
        config.set_parallel_mul(c.options.parallel_mul);
        config.set_direct_arena(c.options.direct_arena);
        config.set_direct_arena_identity_output(c.options.direct_arena_identity_output);

        config.set_opt_level(c.options.opt_level);
        config.set_stack_limit(c.options.stack_limit);
        config.set_num_args(c.options.num_args);
        config.set_coroutines(c.options.coroutines);
        config.set_stable_math(c.options.stable_math);
        config.set_ultra(c.options.ultra);
        if c.options.direct_arena_operation > 1 {
            return Err(anyhow!(
                "direct_arena_operation = {}: 0 or 1",
                c.options.direct_arena_operation
            ));
        }
        config.set_direct_arena_operation(c.options.direct_arena_operation);
        config.opt_ext = c.options.opt_ext;
        if c.options.promote {
            config.set_promote(true);
        }
        if c.options.verify {
            config.set_verify(true);
        }
        if c.options.inline_math {
            config.set_inline_math(true);
        }
        if c.options.inline_math_all {
            config.set_inline_math_all(true);
        }

        config.set_debug_bytecode(c.debug.bytecode);
        config.set_debug_scalar(c.debug.scalar);
        config.set_debug_simd(c.debug.simd);
        config.set_debug_stats(c.debug.stats);
        config.set_debug_topology(c.debug.topology);
        config.set_debug_instructions(c.debug.instructions);
        config.set_debug_lock(c.debug.lock);

        Ok(config)
    }

    /// the name of a compiler type, as `from_name` and symjit.toml spell it
    fn ty_name(ty: &CompilerType) -> &'static str {
        match ty {
            CompilerType::ByteCode => "bytecode",
            CompilerType::Arm => "arm",
            CompilerType::RiscV => "riscv",
            CompilerType::Amd => "amd",
            CompilerType::AmdAVX => "amd-avx",
            CompilerType::AmdSSE => "amd-sse",
            CompilerType::Native => "native",
            CompilerType::Debug => "debug",
        }
    }

    fn ty_from_name(name: &str) -> Result<CompilerType> {
        Ok(match name {
            "bytecode" => CompilerType::ByteCode,
            "arm" => CompilerType::Arm,
            "riscv" => CompilerType::RiscV,
            "amd" => CompilerType::Amd,
            "amd-avx" => CompilerType::AmdAVX,
            "amd-sse" => CompilerType::AmdSSE,
            "native" => CompilerType::Native,
            "debug" => CompilerType::Debug,
            _ => return Err(anyhow!("invalid compiler type {:?}", name)),
        })
    }

    /// The configuration as symjit.toml spells it, with the options in effect on this machine (the
    /// getters: e.g. `use_simd` is false without AVX). `to_exact_toml` has the options as set.
    pub fn to_config_toml(&self) -> ConfigToml {
        let ty = Self::ty_name(&self.ty).into();

        let options: Options = Options {
            use_simd: self.use_simd(),
            enable_simd512: self.is_enabled_simd512(),
            use_threads: self.use_threads(),
            cse: self.cse(),
            fastmath: self.fastmath(),
            complex: self.is_complex(),
            symbolica: self.symbolica(),
            simd_branch: self.simd_branch(),
            compact: self.compact(),
            compress: self.compress(),
            direct: self.direct(),
            fast_complex: self.fast_complex(),
            opt_level: self.opt_level(),
            stack_limit: self.stack_limit(),
            num_args: self.num_args(),
            huge: self.huge(),
            parallel_mul: self.parallel_mul(),
            direct_arena: self.direct_arena(),
            direct_arena_identity_output: self.direct_arena_identity_output(),
            coroutines: self.coroutines(),
            stable_math: self.stable_math(),
            ultra: self.ultra(),
            direct_arena_operation: self.direct_arena_operation(),
            promote: self.test_ext(PROMOTE),
            verify: self.test_ext(VERIFY),
            inline_math: self.test_ext(INLINE_MATH),
            inline_math_all: self.test_ext(INLINE_MATH_ALL),
            opt_ext: self.opt_ext,
        };

        let debug: DebugOptions = DebugOptions {
            bytecode: self.debug_bytecode(),
            scalar: self.debug_scalar(),
            simd: self.debug_simd(),
            stats: self.debug_stats(),
            topology: self.debug_topology(),
            instructions: self.debug_instructions(),
            lock: self.debug_lock(),
        };

        ConfigToml { ty, options, debug }
    }

    /// The configuration as symjit.toml spells it, every option as set (each bit of `opt`, not the
    /// getters, which say what is in effect on this machine), `stack_limit` and `num_args`:
    /// `from_exact_toml` gives back the same configuration. The JSON form (`save_json`) writes it.
    pub fn to_exact_toml(&self) -> ConfigToml {
        let options = Options {
            use_simd: self.test(USE_SIMD),
            enable_simd512: self.test(ENABLE_SIMD512),
            use_threads: self.test(USE_THREADS),
            cse: self.test(CSE),
            fastmath: self.test(FASTMATH),
            complex: self.test(COMPLEX),
            symbolica: self.test(SYMBOLICA),
            simd_branch: self.test(SIMD_BRANCH),
            compact: self.test(COMPACT),
            compress: self.test(COMPRESS),
            direct: self.test(DIRECT),
            fast_complex: self.test(FAST_COMPLEX),
            huge: self.test(HUGE),
            parallel_mul: self.test(PARALLEL_MUL),
            direct_arena: self.test(DIRECT_ARENA),
            direct_arena_identity_output: self.test(DIRECT_ARENA_IDENTITY_OUTPUT),
            opt_level: ((self.opt & OPT_LEVEL_MASK) >> OPT_LEVEL_SHIFT) as u8,
            stack_limit: self.stack,
            num_args: self.args,
            coroutines: self.test(COROUTINES),
            stable_math: self.test(STABLE_MATH),
            ultra: self.test(ULTRA),
            direct_arena_operation: self.direct_arena_operation(),
            promote: self.test_ext(PROMOTE),
            verify: self.test_ext(VERIFY),
            inline_math: self.test_ext(INLINE_MATH),
            inline_math_all: self.test_ext(INLINE_MATH_ALL),
            opt_ext: self.opt_ext,
        };

        let debug = DebugOptions {
            bytecode: self.test(DEBUG_BYTECODE),
            scalar: self.test(DEBUG_SCALAR),
            simd: self.test(DEBUG_SIMD),
            stats: self.test(DEBUG_STATS),
            topology: self.test(DEBUG_TOPOLOGY),
            lock: self.test(DEBUG_LOCK),
            instructions: self.test(DEBUG_INSTRUCTIONS),
        };

        ConfigToml {
            ty: Self::ty_name(&self.ty).into(),
            options,
            debug,
        }
    }

    /// The configuration `to_exact_toml` wrote, bit for bit, with the defined functions of `df`.
    /// Unlike `from_toml` (a user's symjit.toml), every option is taken as it is, and the stack
    /// limit and argument count are not clamped.
    pub fn from_exact_toml(c: &ConfigToml, df: Option<Arc<Defuns>>) -> Result<Config> {
        let o = &c.options;
        let d = &c.debug;

        if o.opt_level as u32 > OPT_LEVEL_MASK >> OPT_LEVEL_SHIFT {
            return Err(anyhow!("opt_level = {}: at most 15", o.opt_level));
        }

        let operation_max = DIRECT_ARENA_OPERATION_MASK >> DIRECT_ARENA_OPERATION_SHIFT;
        if o.direct_arena_operation as u32 > operation_max {
            return Err(anyhow!(
                "direct_arena_operation = {}: at most {}",
                o.direct_arena_operation,
                operation_max
            ));
        }

        let flags = [
            (o.use_simd, USE_SIMD),
            (o.use_threads, USE_THREADS),
            (o.cse, CSE),
            (o.fastmath, FASTMATH),
            (o.enable_simd512, ENABLE_SIMD512),
            (o.complex, COMPLEX),
            (o.symbolica, SYMBOLICA),
            (o.simd_branch, SIMD_BRANCH),
            (o.compact, COMPACT),
            (o.compress, COMPRESS),
            (o.direct, DIRECT),
            (o.fast_complex, FAST_COMPLEX),
            (d.bytecode, DEBUG_BYTECODE),
            (d.scalar, DEBUG_SCALAR),
            (d.simd, DEBUG_SIMD),
            (d.stats, DEBUG_STATS),
            (o.huge, HUGE),
            (o.parallel_mul, PARALLEL_MUL),
            (o.direct_arena, DIRECT_ARENA),
            (o.direct_arena_identity_output, DIRECT_ARENA_IDENTITY_OUTPUT),
            (d.lock, DEBUG_LOCK),
            (o.stable_math, STABLE_MATH),
            (d.topology, DEBUG_TOPOLOGY),
            (d.instructions, DEBUG_INSTRUCTIONS),
            (o.coroutines, COROUTINES),
            (o.ultra, ULTRA),
        ];

        let mut opt = flags
            .iter()
            .fold(0u32, |opt, (on, bit)| if *on { opt | bit } else { opt });
        opt |= (o.opt_level as u32) << OPT_LEVEL_SHIFT;
        opt |= (o.direct_arena_operation as u32) << DIRECT_ARENA_OPERATION_SHIFT;

        Ok(Config {
            opt,
            opt_ext: o.opt_ext
                | if o.promote { PROMOTE } else { 0 }
                | if o.verify { VERIFY } else { 0 }
                | if o.inline_math { INLINE_MATH } else { 0 }
                | if o.inline_math_all {
                    INLINE_MATH_ALL
                } else {
                    0
                },
            ty: Self::ty_from_name(&c.ty)?,
            df,
            stack: o.stack_limit,
            args: o.num_args,
        })
    }

    pub fn to_toml(&self, path: &str) {
        let c = self.to_config_toml();
        let toml = toml::to_string(&c).unwrap();
        let _ = std::fs::write(path, toml);
    }

    pub fn from_defuns(df: Defuns) -> Result<Config> {
        let mut config = Config::default();
        config.set_defuns(df);
        Ok(config)
    }

    /// Sets the user's functions. A second call adds its functions to those already set (a
    /// function of the same name replaces the earlier one); before 2.29.5 it panicked.
    pub fn set_defuns(&mut self, df: Defuns) {
        match &self.df {
            None => self.df = Some(Arc::new(df)),
            Some(old) => {
                let mut merged = Defuns::clone(old);
                merged.funcs.extend(df.funcs);
                merged.boxes.extend(df.boxes);
                self.df = Some(Arc::new(merged));
            }
        }
    }

    fn test(&self, mask: u32) -> bool {
        self.opt & mask != 0
    }

    /// whether the extended option bits of `mask` (`opt_ext`) are set
    fn test_ext(&self, mask: u64) -> bool {
        self.opt_ext & mask != 0
    }

    /// sets or clears the extended option bits of `mask` (`opt_ext`)
    fn set_ext(&mut self, mask: u64, enabled: bool) {
        self.opt_ext = (self.opt_ext & !mask) | if enabled { mask } else { 0 };
    }

    pub fn cross_compiled(&self) -> bool {
        (self.is_amd64() && !cfg!(target_arch = "x86_64"))
            || (self.is_arm64() && !cfg!(target_arch = "aarch64"))
            || (self.is_riscv64() && !cfg!(target_arch = "riscv64"))
    }

    pub fn is_amd64(&self) -> bool {
        (matches!(self.ty, CompilerType::Native) && cfg!(target_arch = "x86_64"))
            || matches!(self.ty, CompilerType::Amd)
            || matches!(self.ty, CompilerType::AmdSSE)
            || matches!(self.ty, CompilerType::AmdAVX)
    }

    pub fn is_arm64(&self) -> bool {
        (matches!(self.ty, CompilerType::Native) && cfg!(target_arch = "aarch64"))
            || matches!(self.ty, CompilerType::Arm)
    }

    pub fn is_riscv64(&self) -> bool {
        (matches!(self.ty, CompilerType::Native) && cfg!(target_arch = "riscv64"))
            || matches!(self.ty, CompilerType::RiscV)
    }

    fn host_has_avx() -> bool {
        // The AVX generators also emit FMA3 instructions (complex products, the
        // `fastmath` fusions), which some AVX CPUs (Intel Sandy and Ivy Bridge) lack.
        #[cfg(target_arch = "x86_64")]
        return is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        return false;
    }

    fn host_has_avx512() -> bool {
        #[cfg(target_arch = "x86_64")]
        // the f64x8 generator uses AVX512DQ too (`vpmovq2m`, `vpmovm2q`, the zmm `vextractf64x2`);
        // every AVX-512 CPU but Xeon Phi (F without DQ) has it
        return is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512dq");
        #[cfg(not(target_arch = "x86_64"))]
        return false;
    }

    /// whether the target CPU has AVX and FMA: the host's, unless `avx512` says so; on a host
    /// that is not x86-64 the code cannot run here, so it is made for symjit's x86-64 baseline,
    /// x86-64-v3 (AVX2, FMA): `amd-sse` still makes SSE code
    fn cpu_has_avx(&self) -> bool {
        self.avx512() || !cfg!(target_arch = "x86_64") || Self::host_has_avx()
    }

    /// whether the target CPU has AVX-512F: the host's, unless `avx512` says so
    fn cpu_has_avx512(&self) -> bool {
        self.avx512() || Self::host_has_avx512()
    }

    /// Whether this host can run the configuration's x86-64 machine code: false for code made
    /// with `avx512` on a CPU without AVX, FMA or AVX-512F (the code is made, but calling it is
    /// an error, as for code of another architecture)
    pub fn runs_on_host(&self) -> bool {
        !(self.is_amd64() && self.avx512() && !(Self::host_has_avx() && Self::host_has_avx512()))
    }

    pub fn has_avx(&self) -> bool {
        self.is_amd64() && !matches!(self.ty, CompilerType::AmdSSE) && self.cpu_has_avx()
    }

    pub fn is_sse(&self) -> bool {
        self.is_amd64() && !self.has_avx()
    }

    pub fn is_window(&self) -> bool {
        self.is_amd64() && cfg!(target_family = "windows")
    }

    pub fn is_bytecode(&self) -> bool {
        matches!(self.ty, CompilerType::ByteCode)
    }

    pub fn is_debug(&self) -> bool {
        matches!(self.ty, CompilerType::Debug)
    }

    pub fn may_fast(&self) -> bool {
        self.is_amd64() || self.is_arm64() || self.is_riscv64()
    }

    pub fn cse(&self) -> bool {
        self.test(CSE)
    }

    pub fn use_simd(&self) -> bool {
        self.test(USE_SIMD) && (self.has_avx() || self.is_arm64())
    }

    pub fn is_enabled_simd512(&self) -> bool {
        self.test(ENABLE_SIMD512)
    }

    pub fn use_simd512(&self) -> bool {
        self.test(ENABLE_SIMD512) && self.test(USE_SIMD) && self.cpu_has_avx512()
    }

    /// `promote`: whether some kernels get the wide MIR (`Builder::prepare_kernel_mirs`), bridged with the
    /// `wide_scratch` registers of their larger register file: on x86-64 the AVX-512 kernel, on
    /// AArch64 and RISC-V every kernel (not the fast function).
    pub fn wants_wide_mir(&self) -> bool {
        self.promote()
            && !self.compress() // compress mode: the shared MIR only
            && (self.is_arm64()
                || self.is_riscv64()
                || (self.is_amd64() && self.has_avx() && self.use_simd512()))
    }

    /// Whether the kernel of `kernel` is compiled from the wide MIR when there is one
    pub fn uses_wide_mir(&self, kernel: Generated) -> bool {
        if self.is_arm64() || self.is_riscv64() {
            kernel != Generated::Fast
        } else {
            kernel == Generated::SimdF64x8
        }
    }

    /// `count_scratch` for the wide MIR: 32 registers on x86-64 (EVEX), 29 on AArch64 and RISC-V
    /// (`FMAP`; three more are the generators' scratch registers)
    pub fn wide_scratch(&self) -> u8 {
        let total = if self.is_arm64() || self.is_riscv64() {
            29
        } else {
            32
        };
        if self.is_complex() {
            (total - 6) / 2
        } else {
            total - 2
        }
    }

    /// `promote`: whether the fast-complex scalar kernel gets its own MIR (`Builder::prepare_kernel_mirs`),
    /// bridged with the registers its generator has (a complex value per register: x86-64 12,
    /// AArch64 27), not the few the complexified kernels leave for the MIR they share
    /// (`count_scratch`: a complex value in two registers).
    pub fn wants_fast_complex_mir(&self) -> bool {
        self.is_complex()
            && self.fast_complex()
            && self.promote()
            && !self.compress() // compress mode: the shared MIR only
            && self.addressable_gens(Generated::Scalar, true) > self.count_scratch()
    }

    pub fn simd_branch(&self) -> bool {
        self.test(SIMD_BRANCH) && (self.has_avx() || self.is_arm64())
    }

    pub fn use_threads(&self) -> bool {
        self.test(USE_THREADS)
    }

    pub fn fastmath(&self) -> bool {
        self.test(FASTMATH) && (self.has_avx() || self.is_arm64() || self.is_riscv64())
    }

    pub fn compact(&self) -> bool {
        self.test(COMPACT)
    }

    pub fn compress(&self) -> bool {
        self.test(COMPRESS)
    }

    pub fn coroutines(&self) -> bool {
        self.test(COROUTINES)
    }

    pub fn direct(&self) -> bool {
        self.test(DIRECT)
    }

    pub fn huge(&self) -> bool {
        self.test(HUGE)
    }

    pub fn parallel_mul(&self) -> bool {
        self.test(PARALLEL_MUL)
    }

    /// Range-safe complex arithmetic: complex division (and `recip`), `abs` and `sqrt` scale
    /// their operands by a power of two, so they do not overflow or underflow unless the result
    /// does, and negative integer powers take the reciprocal before the power. The scaling is
    /// exact, so results in the normal range keep the bits of the default code.
    pub fn stable_math(&self) -> bool {
        self.test(STABLE_MATH)
    }

    /// Calls subroutines through their `_ultra` entries, which take the first arguments packed
    /// (independent of `opt_level`). The SSE backend has no `_ultra` entries.
    pub fn ultra(&self) -> bool {
        self.test(ULTRA) && !self.is_sse()
    }

    /// Uses pointer descriptors for scalar inputs to a direct arena application.
    pub fn direct_arena(&self) -> bool {
        self.test(DIRECT_ARENA)
    }

    /// Destination operation used by a direct arena application.
    pub fn direct_arena_operation(&self) -> u8 {
        ((self.opt & DIRECT_ARENA_OPERATION_MASK) >> DIRECT_ARENA_OPERATION_SHIFT) as u8
    }

    /// Stores outputs without complex-scalar scaling.
    pub fn direct_arena_identity_output(&self) -> bool {
        true
        //self.test(DIRECT_ARENA_IDENTITY_OUTPUT)
    }

    pub fn debug_bytecode(&self) -> bool {
        self.test(DEBUG_BYTECODE)
    }

    pub fn debug_scalar(&self) -> bool {
        self.test(DEBUG_SCALAR)
    }

    pub fn debug_simd(&self) -> bool {
        self.test(DEBUG_SIMD)
    }

    pub fn debug_stats(&self) -> bool {
        self.test(DEBUG_STATS)
    }

    pub fn debug_topology(&self) -> bool {
        self.test(DEBUG_TOPOLOGY)
    }

    pub fn debug_instructions(&self) -> bool {
        self.test(DEBUG_INSTRUCTIONS)
    }

    pub fn debug_lock(&self) -> bool {
        self.test(DEBUG_LOCK)
    }

    pub fn opt_level(&self) -> u8 {
        let level = ((self.opt & OPT_LEVEL_MASK) >> OPT_LEVEL_SHIFT) as u8;

        if self.is_sse() {
            level.min(2)
        } else {
            level
        }
    }

    pub fn stack_limit(&self) -> usize {
        self.stack
    }

    pub fn yield_every(&self) -> usize {
        if self.coroutines() {
            10000
        } else {
            0
        }
    }

    pub fn lockstep(&self) -> usize {
        if self.coroutines() {
            256
        } else {
            0
        }
    }

    pub fn num_args(&self) -> u32 {
        self.args
    }

    pub fn compiler_type(&self) -> CompilerType {
        if self.has_avx() {
            CompilerType::AmdAVX
        } else if self.is_amd64() {
            // a fallback (`amd`, `native` on an x86-64 CPU without AVX): an explicit `amd-sse` is
            // what was asked for (the Python package warns of its deprecation); once per session
            if matches!(self.ty, CompilerType::AmdSSE) {
                return CompilerType::AmdSSE;
            }
            static SSE_WARNED: AtomicBool = AtomicBool::new(false);
            if !SSE_WARNED.swap(true, Ordering::Relaxed) {
                // on stderr: stdout is the output of tools built on symjit (sjb2asm)
                eprintln!("warning: fallback to SSE instructions is deprecated and will be removed in a future version.");
                eprintln!(
                    "warning (cont.): the minimum x86-64 profile will be raised to x86-64-v3."
                );
            }
            CompilerType::AmdSSE
        } else if self.is_arm64() {
            CompilerType::Arm
        } else if self.is_riscv64() {
            CompilerType::RiscV
        } else if self.is_bytecode() {
            CompilerType::ByteCode
        } else if self.is_debug() {
            CompilerType::Debug
        } else {
            unreachable!()
        }
    }

    pub fn kernel_type(&self) -> KernelType {
        if self.symbolica() && !self.direct_arena() {
            KernelType::RowFirst
        } else {
            KernelType::ColumnFirst(false)
        }
    }

    pub fn native_compiler_type(&self) -> CompilerType {
        let config = Config::new(CompilerType::Native, self.opt).unwrap();
        config.compiler_type()
    }

    /// The registers the MIR every kernel shares is sized for: the 16 of the smallest register
    /// file (x86-64 SSE/AVX) on every target, so that it is portable. Before 2.30, AArch64 and
    /// RISC-V had 29 at `opt_level` 3; their kernels now get those from the wide MIR
    /// (`wants_wide_mir`).
    pub fn available_registers(&self) -> u8 {
        16
    }

    /// The `Gen` registers, `Gen(0)` to `Gen(n - 1)`, that the generator of `kernel` can encode on
    /// this target; `direct_complex` for the fast-complex generators, which take complex MIR as
    /// it is (not complexified). A MIR with a register beyond it would be encoded as another
    /// register, so the generators refuse it (`Mir::check_gens`).
    ///
    /// - x86-64: `Gen(n)` is xmm(n + 2) (xmm(n + 4) in the fast-complex generators); VEX and the
    ///   legacy SSE encoding reach xmm15, EVEX (the AVX-512 kernel) xmm31
    /// - AArch64 and RISC-V: `FMAP`, whose entries 27 to 29 are the generators' scratch registers
    ///   (T0 to T2 on AArch64) and 30, 31 `Ret` and `Temp`
    pub fn addressable_gens(&self, kernel: Generated, direct_complex: bool) -> u8 {
        if self.is_arm64() || self.is_riscv64() {
            27
        } else {
            let last = if kernel == Generated::SimdF64x8 {
                31
            } else {
                15
            };
            if direct_complex {
                last + 1 - 4
            } else {
                last + 1 - 2
            }
        }
    }

    /// The most `Gen` registers any kernel of this target can encode (the bound of a loaded MIR):
    /// for complex MIR that is not complexified, also those its complexified form (`Gen(n)` to
    /// `Gen(4 + 2n)`, `Gen(5 + 2n)`) can, which the bytecode and the real generators run.
    pub fn loadable_gens(&self, complex_uncomplexified: bool) -> u8 {
        // x86-64 and the bytecode (which has every register the binary MIR encodes): xmm31
        let widest = if self.is_arm64() || self.is_riscv64() {
            Generated::Scalar
        } else {
            Generated::SimdF64x8
        };
        let real = self.addressable_gens(widest, false);
        if complex_uncomplexified {
            self.addressable_gens(widest, true).min((real - 4) / 2)
        } else {
            real
        }
    }

    pub fn count_scratch(&self) -> u8 {
        if !self.is_complex() {
            self.available_registers() - 2
        }
        /*
        else if self.fast_complex() && !self.use_simd() && (self.is_arm64() || self.is_riscv64())
        {
            self.available_registers() - 5
        }
        */
        else {
            (self.available_registers() - 6) / 2
        }
    }

    /// The user's function (`set_defuns`) a call of `op` reaches, if any: the function
    /// registered as `op`, or in a complex program the complex one (`add_unary_complex`,
    /// `add_binary_complex`, stored as `cplx_<op>`). A user function shadows the built-in
    /// function of the same name (`Mir::find_op` looks the user's up first).
    pub fn user_func(&self, op: &str) -> Option<&Func> {
        let df = self.df.as_ref()?;
        df.funcs.get(op).or_else(|| {
            if self.is_complex() {
                df.funcs.get(&format!("cplx_{}", op))
            } else {
                None
            }
        })
    }

    /// Whether a call of `op` passes its arguments in registers (the built-in functions and
    /// the user's plain functions: `add_unary`, `add_binary`, ...) rather than in the `__Arg`
    /// slots (sliced functions, applets, recursive calls). The user's function decides, if
    /// there is one, so that it can shadow a built-in function of either kind.
    pub fn call_by_register(&self, op: &str) -> bool {
        if op == "@self" {
            return false;
        }
        match self.user_func(op) {
            Some(Func::Slice { .. } | Func::App(_) | Func::Recursive) => false,
            Some(_) => true,
            None => VirtualTable::from_str(op).is_ok() || op.starts_with("composer_"),
        }
    }

    /// The kind of function a call of `op` reaches, as saved applications record it (version 5)
    /// and `Application::load` checks it: `builtin` (symjit's function or operator), the user's
    /// `unary`, `binary`, `unary_complex`, `binary_complex` (arguments in registers), `sliced`,
    /// `applet` or `self` (arguments in memory), or `undefined`. A program compiled for one kind
    /// gives wrong values with another (the arguments are passed differently), and a call of a
    /// user function that is not defined cannot run.
    pub fn call_kind(&self, op: &str) -> &'static str {
        if op == "@self" {
            return "self";
        }
        match self.user_func(op) {
            Some(Func::Unary(_)) => "unary",
            Some(Func::Binary(_)) => "binary",
            Some(Func::UnaryCplx(_)) => "unary_complex",
            Some(Func::BinaryCplx(_)) => "binary_complex",
            Some(Func::PairedUnary(_)) => "paired",
            Some(Func::Slice { .. }) => "sliced",
            Some(Func::App(_)) => "applet",
            Some(Func::Recursive) => "self",
            None => {
                let builtin = VirtualTable::from_str(op).is_ok()
                    || (self.is_complex()
                        && VirtualTable::from_str(&format!("cplx_{}", op)).is_ok())
                    || is_operator_name(op);
                if builtin {
                    "builtin"
                } else {
                    "undefined"
                }
            }
        }
    }

    /// The name of a function called through the `Composer` (Rust, Symbolica): `log` is the
    /// natural logarithm there (`ln`), as in Symbolica, unless the user registered a function
    /// named `log`. (In SymPy and CellML models, a real `log` is the decimal logarithm.) An
    /// operator of symjit (`abs`, `floor`, `min`, ...) cannot be redefined: calling a user
    /// function with such a name is an error rather than a silent call of the operator.
    pub fn composer_fun(&self, op: &str) -> Result<String> {
        if self.user_func(op).is_some() {
            let oper = Operation::new(op);
            if self.is_intrinsic_unary(&oper) || self.is_intrinsic_binary(&oper) {
                return Err(anyhow!(
                    "`{}` is an operator of symjit and cannot be redefined by a user function",
                    op
                ));
            }
            Ok(op.into())
        } else if op == "log" {
            Ok("ln".into())
        } else {
            Ok(op.into())
        }
    }

    pub fn is_external_func(&self, op: &str) -> bool {
        if op == "@self" {
            true
        } else if let Some(df) = &self.df {
            matches!(df.funcs.get(op), Some(Func::Slice { .. }))
                || matches!(df.funcs.get(op), Some(Func::App { .. }))
        } else {
            false
        }
    }

    pub fn is_kernel_func(&self, op: &str) -> bool {
        if op == "@self" {
            true
        } else if let Some(df) = &self.df {
            matches!(
                df.funcs.get(op),
                Some(Func::App { .. }) | Some(Func::Recursive)
            )
        } else {
            false
        }
    }

    /// How many of a funclet's arguments (compress mode) `promote` lowers: their `SaveArgs`
    /// becomes moves from `Reg::Raw(i)` (argument i in machine register i; complexified, a complex
    /// argument i in the pair 2i, 2i + 1) and a `SaveArgs` from this count on. Every kernel
    /// compiled from the MIR takes at least these in registers (x86-64: real 16, xmm0-15, the
    /// AVX-512 kernel 32; complex 8 in pairs, the AVX-512 kernel 16, the fast-complex kernel 16
    /// packed; AArch64 and RISC-V: real 32, complex 16 in pairs, AArch64's fast-complex kernel 32
    /// packed); each saves the others it takes in registers itself. The lowered MIR is never
    /// saved (`MirKind::Saved`), so the counts may differ by target.
    pub fn register_args(&self, complex: bool) -> u8 {
        match (self.is_amd64(), complex) {
            (true, false) => 16,
            (true, true) => 8,
            (false, false) => 32,
            (false, true) => 16,
        }
    }

    pub fn location(&self, arg: u8) -> Loc {
        let k = if self.is_complex() { 2 } else { 1 };
        Loc::Stack(SPILL_AREA as u32 + k * arg as u32)
    }

    pub fn symbolica(&self) -> bool {
        self.test(SYMBOLICA)
    }

    pub fn is_complex(&self) -> bool {
        self.test(COMPLEX)
    }

    pub fn fast_complex(&self) -> bool {
        self.test(FAST_COMPLEX) && (self.has_avx() || self.is_arm64())
    }

    /// Sets of optimization level. The valid values are 0, 1, 2, which roughly correspond to gcc O0, O1, and O2 levels.
    pub fn set_opt_level(&mut self, opt_level: u8) {
        if !self.debug_lock() {
            self.opt = (self.opt & !OPT_LEVEL_MASK) | ((opt_level as u32) << OPT_LEVEL_SHIFT);
        }
    }

    /// Enables Common-Subexpression-Elimination.
    pub fn set_cse(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.opt = (self.opt & !CSE) | if enabled { CSE } else { 0 };
        }
    }

    /// Enables fastmath mode. The main effect is to generate fused-multiply-addition
    /// instructions if possible.
    pub fn set_fastmath(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.opt = (self.opt & !FASTMATH) | if enabled { FASTMATH } else { 0 };
        }
    }

    /// Enables SIMD mode.
    pub fn set_simd(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.opt = (self.opt & !USE_SIMD) | if enabled { USE_SIMD } else { 0 };
        }
    }

    /// Enables SIMD mode.
    pub fn enable_simd512(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.opt = (self.opt & !ENABLE_SIMD512) | if enabled { ENABLE_SIMD512 } else { 0 };
        }
    }

    /// Enables forced SIMD branching mode.
    pub fn set_simd_branch(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.opt = (self.opt & !SIMD_BRANCH) | if enabled { SIMD_BRANCH } else { 0 };
        }
    }

    /// Enables Complex Numbers.
    pub fn set_complex(&mut self, enabled: bool) {
        self.opt = (self.opt & !COMPLEX) | if enabled { COMPLEX } else { 0 };
    }

    /// Register promotion (`set_promote`, or `opt_level` 3): the bridge allocator moves stack slots,
    /// and inputs only read, to registers free over their live interval. The MIR it writes (the
    /// one saved) is portable: sized for the 16 registers of the smallest register file (x86-64
    /// SSE/AVX). Kernels with more registers (x86-64 AVX-512, AArch64, RISC-V) and the fast-complex
    /// scalar kernel are compiled from copies bridged with theirs, made at run time (and again when
    /// an application is loaded). In compress mode, only the shared MIR, allocated a funclet at a
    /// time, with the funclets' `SaveArgs` lowered to moves from their arguments' registers
    /// (`Reg::Raw`, `Config::register_args`). Not in code with loops.
    pub fn promote(&self) -> bool {
        self.test_ext(PROMOTE) || self.test_ext(DAG) || self.opt_level() >= 3
    }

    /// `dag`: `promote`'s register pass is the `dag` allocator (`crate::dag`), a global
    /// allocation by next use over the program's DAG, for small straight-line programs; programs
    /// it cannot take get the bridge allocator. Implies `promote`.
    pub fn dag(&self) -> bool {
        self.test_ext(DAG)
    }

    /// `avx512`: x86-64 machine code for a CPU with AVX, FMA and AVX-512F, without checking the
    /// host's (`ty = "amd;avx512=true"`): to make AVX-512 kernels or their MIR (`json-wide`) on
    /// another host. With `enable_simd512`, the SIMD kernel is the AVX-512 one. The code runs
    /// only on a host with these features (`runs_on_host`).
    pub fn avx512(&self) -> bool {
        self.test_ext(AVX512)
    }

    /// Assumes a target CPU with AVX, FMA and AVX-512F (`avx512`).
    pub fn set_avx512(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.set_ext(AVX512, enabled);
        }
    }

    /// `verify`: every kernel the application compiles (scalar, SIMD, fast: all compiled at once)
    /// is checked by the register verifier (`Application::verify`, cargo feature `disasm`), and
    /// a kernel with errors (a read of a register or memory slot holding no value, an output not
    /// written) fails the compilation. For testing: it costs a disassembly and a data-flow
    /// analysis per kernel.
    pub fn verify(&self) -> bool {
        self.test_ext(VERIFY)
    }

    /// Enables the register verifier (`verify`).
    pub fn set_verify(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.set_ext(VERIFY, enabled);
        }
    }

    /// `inline_math`: the SIMD kernel computes `exp`, `ln`, `log10`, `sin`, `cos`, the hyperbolic
    /// functions and `erf` itself (`crate::libm`), on all lanes at once, instead of calling the C library once
    /// per lane. The other kernels call the C functions, whose results can differ by a few units in the
    /// last place. In complex programs too, where real arguments take the real functions. With fused
    /// multiply-adds only (not `amd-sse`); elsewhere the option has no effect. The MIR saved does not
    /// change.
    pub fn inline_math(&self) -> bool {
        self.test_ext(INLINE_MATH | INLINE_MATH_ALL) && self.may_inline_math()
    }

    /// `inline_math_all`: every kernel and the interpreter compute them, with the same bits. For
    /// tests: the C library's functions are faster for one real value at a time. Implies `inline_math`.
    /// In a complex program the functions have the same bits, complex products and quotients need not. A
    /// complex program that calls such functions has no fast-complex kernel then (its registers hold
    /// complex values, the functions compute with real ones): `Application::with_mir`.
    pub fn inline_math_all(&self) -> bool {
        self.test_ext(INLINE_MATH_ALL) && self.may_inline_math()
    }

    fn may_inline_math(&self) -> bool {
        self.has_avx() || self.is_arm64() || self.is_riscv64() || self.is_bytecode()
    }

    /// Enables the inlined math functions in the SIMD kernel (`inline_math`).
    pub fn set_inline_math(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.set_ext(INLINE_MATH, enabled);
        }
    }

    /// Enables the inlined math functions in every kernel (`inline_math_all`).
    pub fn set_inline_math_all(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.set_ext(INLINE_MATH_ALL, enabled);
        }
    }

    /// Enables the `dag` register allocator (`dag`).
    pub fn set_dag(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.set_ext(DAG, enabled);
        }
    }

    /// Enables register promotion (`promote`).
    pub fn set_promote(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.set_ext(PROMOTE, enabled);
        }
    }

    /// Enables Fast Complex (using SIMD instructions in the scalar code).
    pub fn set_fast_complex(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.opt = (self.opt & !FAST_COMPLEX) | if enabled { FAST_COMPLEX } else { 0 };
        }
    }

    /// Enables Multi-threading.
    pub fn set_threads(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.opt = (self.opt & !USE_THREADS) | if enabled { USE_THREADS } else { 0 };
        }
    }

    /// Enables Symbolica Mode.
    pub fn set_symbolica(&mut self, enabled: bool) {
        self.opt = (self.opt & !SYMBOLICA) | if enabled { SYMBOLICA } else { 0 };
    }

    /// Compact stack frame.
    pub fn set_compact(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.opt = (self.opt & !COMPACT) | if enabled { COMPACT } else { 0 };
        }
    }

    /// Memory-saver mode for very large inputs.
    pub fn set_compress(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.opt = (self.opt & !COMPRESS) | if enabled { COMPRESS } else { 0 };
        }
    }

    /// Use co-routines for single-threaded vectorized code.
    pub fn set_coroutines(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.opt = (self.opt & !COROUTINES) | if enabled { COROUTINES } else { 0 };
        }
    }

    /// Direct translation from Symbolica IR to Symjit IR.
    /// This is a typo but is kept for compatibility.
    pub fn set_dicect(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.opt = (self.opt & !DIRECT) | if enabled { DIRECT } else { 0 };
        }
    }

    /// Direct translation from Symbolica IR to Symjit IR.
    pub fn set_direct(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.opt = (self.opt & !DIRECT) | if enabled { DIRECT } else { 0 };
        }
    }

    /// Huge paged to reduce TLB pressure.
    pub fn set_huge(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.opt = (self.opt & !HUGE) | if enabled { HUGE } else { 0 };
        }
    }

    /// Merge serial complex multiplications into parallel operation.
    pub fn set_parallel_mul(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.opt = (self.opt & !PARALLEL_MUL) | if enabled { PARALLEL_MUL } else { 0 };
        }
    }

    /// Enables range-safe complex arithmetic (see `stable_math`).
    pub fn set_stable_math(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.opt = (self.opt & !STABLE_MATH) | if enabled { STABLE_MATH } else { 0 };
        }
    }

    /// Enables the `_ultra` subroutine calls (see `ultra`).
    pub fn set_ultra(&mut self, enabled: bool) {
        if !self.debug_lock() {
            self.opt = (self.opt & !ULTRA) | if enabled { ULTRA } else { 0 };
        }
    }

    /// Enables the direct arena scalar-input ABI.
    pub fn set_direct_arena(&mut self, enabled: bool) {
        self.opt = (self.opt & !DIRECT_ARENA) | if enabled { DIRECT_ARENA } else { 0 };
    }

    /// Sets the direct arena destination operation encoded in portable MIR.
    pub fn set_direct_arena_operation(&mut self, operation: u8) {
        assert!(operation <= 1, "invalid direct arena destination operation");
        self.opt = (self.opt & !DIRECT_ARENA_OPERATION_MASK)
            | ((operation as u32) << DIRECT_ARENA_OPERATION_SHIFT);
    }

    /// Selects identity output scaling independently of the operation.
    pub fn set_direct_arena_identity_output(&mut self, enabled: bool) {
        self.opt = (self.opt & !DIRECT_ARENA_IDENTITY_OUTPUT)
            | if enabled {
                DIRECT_ARENA_IDENTITY_OUTPUT
            } else {
                0
            };
    }

    /// Dump bytecode for debugging
    pub fn set_debug_bytecode(&mut self, enabled: bool) {
        self.opt = (self.opt & !DEBUG_BYTECODE) | if enabled { DEBUG_BYTECODE } else { 0 };
    }

    /// Dump scalar binary for debugging
    pub fn set_debug_scalar(&mut self, enabled: bool) {
        self.opt = (self.opt & !DEBUG_SCALAR) | if enabled { DEBUG_SCALAR } else { 0 };
    }

    /// Dump simd binary for debugging
    pub fn set_debug_simd(&mut self, enabled: bool) {
        self.opt = (self.opt & !DEBUG_SIMD) | if enabled { DEBUG_SIMD } else { 0 };
    }

    /// Print stats for debugging
    pub fn set_debug_stats(&mut self, enabled: bool) {
        self.opt = (self.opt & !DEBUG_STATS) | if enabled { DEBUG_STATS } else { 0 };
    }

    /// Print topology information for debugging
    pub fn set_debug_topology(&mut self, enabled: bool) {
        self.opt = (self.opt & !DEBUG_TOPOLOGY) | if enabled { DEBUG_TOPOLOGY } else { 0 };
    }

    /// Print instructions for deugging
    pub fn set_debug_instructions(&mut self, enabled: bool) {
        self.opt = (self.opt & !DEBUG_INSTRUCTIONS) | if enabled { DEBUG_INSTRUCTIONS } else { 0 };
    }

    /// Print stats for debugging
    pub fn set_debug_lock(&mut self, enabled: bool) {
        self.opt = (self.opt & !DEBUG_LOCK) | if enabled { DEBUG_LOCK } else { 0 };
    }

    pub fn set_stack_limit(&mut self, stack_limit: usize) {
        self.stack = stack_limit.max(DEFAULT_STACK_LIMIT);
    }

    pub fn set_num_args(&mut self, num_args: u32) {
        if num_args > SLICE_CAP as u32 {
            eprintln!("Warning! Max number of arguments is {}.", SLICE_CAP);
        }
        self.args = num_args.clamp(COMPRESSED_ARGS_CAP as u32, SLICE_CAP as u32);
    }

    pub fn fixed(&self) -> u32 {
        if self.is_complex() {
            2 * self.num_args() + SPILL_AREA as u32
        } else {
            self.num_args() + SPILL_AREA as u32
        }
    }

    pub fn max_lanes(&self) -> usize {
        if self.use_simd512() {
            8
        } else if self.use_simd() && self.has_avx() {
            4
        } else if self.use_simd() && self.is_arm64() {
            2
        } else {
            1
        }
    }

    pub fn sizeof(&self) -> usize {
        if self.is_complex() {
            2
        } else {
            1
        }
    }

    pub fn set_option(&mut self, option: &str, val: &str) -> Result<()> {
        match option {
            "use_simd" => {
                self.set_simd(val.parse::<bool>()?);
            }
            "enable_simd512" => {
                self.enable_simd512(val.parse::<bool>()?);
            }
            "use_threads" => {
                self.set_threads(val.parse::<bool>()?);
            }
            "cse" => {
                self.set_cse(val.parse::<bool>()?);
            }
            "fastmath" => {
                self.set_fastmath(val.parse::<bool>()?);
            }
            "complex" => {
                self.set_complex(val.parse::<bool>()?);
            }
            "symbolica" => {
                self.set_symbolica(val.parse::<bool>()?);
            }
            "simd_branch" => {
                self.set_simd_branch(val.parse::<bool>()?);
            }
            "compact" => {
                self.set_compact(val.parse::<bool>()?);
            }
            "compress" => {
                self.set_compress(val.parse::<bool>()?);
            }
            "direct" => {
                self.set_direct(val.parse::<bool>()?);
            }
            "fast_complex" => {
                self.set_fast_complex(val.parse::<bool>()?);
            }
            "promote" => {
                self.set_promote(val.parse::<bool>()?);
            }
            "dag" => {
                self.set_dag(val.parse::<bool>()?);
            }
            "avx512" => {
                self.set_avx512(val.parse::<bool>()?);
            }
            "verify" => {
                self.set_verify(val.parse::<bool>()?);
            }
            "inline_math" => {
                self.set_inline_math(val.parse::<bool>()?);
            }
            "inline_math_all" => {
                self.set_inline_math_all(val.parse::<bool>()?);
            }
            "huge" => {
                self.set_huge(val.parse::<bool>()?);
            }
            "parallel_mul" => {
                self.set_parallel_mul(val.parse::<bool>()?);
            }
            "coroutines" => {
                self.set_coroutines(val.parse::<bool>()?);
            }
            "stable_math" => {
                self.set_stable_math(val.parse::<bool>()?);
            }
            "ultra" => {
                self.set_ultra(val.parse::<bool>()?);
            }
            "opt_level" => {
                self.set_opt_level(val.parse::<u8>()?);
            }
            "stack_limit" => {
                self.set_stack_limit(val.parse::<usize>()?);
            }
            "num_args" => {
                self.set_num_args(val.parse::<u32>()?);
            }
            "debug_bytecode" => {
                self.set_debug_bytecode(val.parse::<bool>()?);
            }
            "debug_scalar" => {
                self.set_debug_scalar(val.parse::<bool>()?);
            }
            "debug_simd" => {
                self.set_debug_simd(val.parse::<bool>()?);
            }
            "debug_stats" => {
                self.set_debug_stats(val.parse::<bool>()?);
            }
            "debug_topology" => {
                self.set_debug_topology(val.parse::<bool>()?);
            }
            _ => return Err(anyhow!("option {} is not recognized.", option)),
        }

        Ok(())
    }

    pub fn can_compile(&self) -> Result<()> {
        if let Some(df) = &self.df {
            for (name, f) in &df.funcs {
                if let Func::App(app) = f {
                    let c = &app.config;

                    if c.is_complex() {
                        if !self.is_complex() {
                            return Err(anyhow!(
                                "Inner app {} is defined as complex, whereas the main app is real.",
                                name
                            ));
                        }

                        if app.count_obs != 2 {
                            return Err(anyhow!("Inner app {} should have only one output.", name));
                        }
                    } else {
                        if self.is_complex() {
                            return Err(anyhow!(
                                "Inner app {} is defined as real, whereas the main app is complex.",
                                name
                            ));
                        }

                        if app.count_obs != 1 {
                            return Err(anyhow!("Inner app {} should have only one output.", name));
                        }
                    }

                    if !c.use_simd() && self.use_simd() {
                        return Err(anyhow!(
                            "Inner app {} should use SIMD since the main app does.",
                            name
                        ));
                    }
                }
            }
        }

        Ok(())
    }
}

impl Config {
    /// symjit's built-in configuration, without reading a configuration file: what `default`
    /// returns when there is no `symjit.toml`. symjit uses it inside (an empty MIR or builder,
    /// a version-3 file's argument count), so that a configuration passed by the caller is
    /// the only one in effect, and no file is read.
    pub fn builtin() -> Config {
        Config::new(
            CompilerType::Native,
            USE_SIMD
                | CSE
                | SYMBOLICA
                | COMPACT
                | FASTMATH
                | FAST_COMPLEX
                // | DIRECT
                | PARALLEL_MUL
                // | STABLE_MATH
                | (2 << OPT_LEVEL_SHIFT)
                | DIRECT_ARENA_IDENTITY_OUTPUT,
        )
        .unwrap()
    }
}

/// The default configuration: `Config::builtin`, or the file named by `$SYMJIT_TOML`, or
/// `./symjit.toml`, if there is one. A file that cannot be read is ignored, with a warning on
/// stderr the first time only.
impl Default for Config {
    fn default() -> Config {
        let toml = match std::env::var("SYMJIT_TOML") {
            Ok(toml) => toml,
            Err(_) => "symjit.toml".into(),
        };

        // A path whose existence cannot be checked, or a file that cannot be read or parsed
        // (e.g. an unrelated `symjit.toml` in the working directory), is reported and ignored:
        // panicking here would abort every caller, including loads of valid saved applications.
        let configured = match std::fs::exists(&toml) {
            Ok(true) => Self::from_toml(&toml, 0).map(Some),
            Ok(false) => Ok(None),
            Err(error) => Err(error.into()),
        }
        .unwrap_or_else(|error| {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                eprintln!("warning: ignoring SymJIT configuration file {toml}: {error}");
            });
            None
        });

        configured.unwrap_or_else(Config::builtin)
    }
}

// the list of intrinsic unary ops, i.e., operations that can be implemented directly in
// machine code
const UNARY: &[&str] = &[
    "abs",
    "abs2",
    "not",
    "neg",
    "root",
    "real_root",
    "square",
    "cube",
    "recip",
    "round",
    "floor",
    "ceiling",
    "trunc",
    "frac",
    "_powi_",
    "_call_",
    "real",
    "imaginary",
    "conjugate",
    "iszero",
    "isnotzero",
    "times_i",
    "times_neg_i",
];

/// Whether `name` is an operator of symjit (an intrinsic operation, compiled inline): such a
/// name cannot be given to a user function.
pub fn is_operator_name(name: &str) -> bool {
    UNARY.contains(&name) || BINARY.contains(&name)
}

// the list of intrinsic binary ops, i.e., operations that can be implemented directly in
// machine code
const BINARY: &[&str] = &[
    "plus",
    "minus",
    "times",
    "divide",
    "rem",
    "gt",
    "geq",
    "lt",
    "leq",
    "eq",
    "neq",
    "and",
    "or",
    "xor",
    "_ifelse_",
    "_powi_mod_",
    "_call_",
    "min",
    "max",
    "heaviside",
    "complex",
];

impl Config {
    pub fn is_intrinsic_unary(&self, op: &Operation) -> bool {
        match op {
            Operation::Op(s) => UNARY.contains(&s.as_str()),
            _ => false,
        }
    }

    pub fn is_intrinsic_binary(&self, op: &Operation) -> bool {
        match op {
            Operation::Plus | Operation::Minus | Operation::Times | Operation::Divide => true,
            Operation::Op(s) => BINARY.contains(&s.as_str()),
        }
    }

    pub fn symbolica_fun(&self, fun: &str, is_real: bool) -> String {
        // a user function shadows the built-in one, under either name
        if self.user_func(fun).is_some() {
            return fun.into();
        }
        if let Some(op) = fun.strip_prefix("symbolica_")
            && self.user_func(op).is_some()
        {
            return op.into();
        }

        if fun == "symbolica_sqrt" {
            if is_real {
                "real_root".into()
            } else {
                "root".into()
            }
        } else if let Some(op) = fun.strip_prefix("symbolica_") {
            // Aliases
            let op = match op {
                "log" => "ln", // because of discrepency between real/complex log/ln
                "imag" => "imaginary",
                "conj" => "conjugate",
                "asin" => "arcsin",
                "acos" => "arccos",
                "atan" => "arctan",
                "asinh" => "arcsinh",
                "acosh" => "arccosh",
                "atanh" => "arctanh",
                op => op,
            };

            let oper = Operation::new(op);

            if self.is_intrinsic_unary(&oper)
                || self.is_intrinsic_binary(&oper)
                || (!self.is_complex() && VirtualTable::from_str(op).is_ok())
                || (self.is_complex() && VirtualTable::from_str(&format!("cplx_{}", op)).is_ok())
            {
                op.into()
            } else {
                fun.into()
            }
        } else {
            fun.into()
        }
    }
}

impl Storage for Config {
    fn save(&self, stream: &mut impl Write) -> Result<()> {
        stream.write_all(&Self::MAGIC.to_le_bytes())?;

        let ty: usize = match self.ty {
            CompilerType::Native => 0,
            CompilerType::Amd => 1,
            CompilerType::AmdAVX => 2,
            CompilerType::AmdSSE => 3,
            CompilerType::Arm => 4,
            CompilerType::RiscV => 5,
            CompilerType::ByteCode => 6,
            CompilerType::Debug => 7,
        };

        let val: usize = (self.opt as usize) | (ty << 32);
        stream.write_all(&val.to_le_bytes())?;

        let val: usize = self.stack_limit();
        stream.write_all(&val.to_le_bytes())?;

        let val: usize = self.num_args() as usize;
        stream.write_all(&val.to_le_bytes())?;

        // sjb version 5
        stream.write_all(&self.opt_ext.to_le_bytes())?;

        Ok(())
    }

    fn load_with_version(stream: &mut impl Read, config: &Self, version: usize) -> Result<Self> {
        let mut bytes: [u8; 8] = [0; 8];

        stream.read_exact(&mut bytes)?;

        if usize::from_le_bytes(bytes) != Self::MAGIC {
            return Err(anyhow!("invalid magic number (Config)"));
        }

        stream.read_exact(&mut bytes)?;
        let val = usize::from_le_bytes(bytes);
        let opt: u32 = (val & 0xffffffff) as u32;
        let ty: u32 = (val >> 32) as u32;

        // sjb version 3 (symjit 2.22 to 2.26) saves neither the stack limit nor the argument
        // count; version 4 (2.27 on) saves both
        let (stack, args): (usize, u32) = if version == 3 {
            (DEFAULT_STACK_LIMIT, Config::builtin().num_args())
        } else {
            stream.read_exact(&mut bytes)?;
            let stack = usize::from_le_bytes(bytes);
            stream.read_exact(&mut bytes)?;
            (stack, usize::from_le_bytes(bytes) as u32)
        };

        // version 5 (2.29.5 on) adds the extended options
        let opt_ext = if version >= 5 {
            stream.read_exact(&mut bytes)?;
            u64::from_le_bytes(bytes)
        } else {
            0
        };

        let ty: CompilerType = match ty {
            0 => CompilerType::Native,
            1 => CompilerType::Amd,
            2 => CompilerType::AmdAVX,
            3 => CompilerType::AmdSSE,
            4 => CompilerType::Arm,
            5 => CompilerType::RiscV,
            6 => CompilerType::ByteCode,
            7 => CompilerType::Debug,
            _ => return Err(anyhow!("invalid compiler type value.")),
        };

        let loaded = Config {
            opt,
            opt_ext,
            ty,
            df: config.df.clone(),
            stack,
            args,
        };
        loaded.check_loaded()?;
        Ok(loaded)
    }

    /// the configuration as symjit.toml spells it, every option as set (`to_exact_toml`)
    fn save_json(&self) -> Result<serde_json::Value> {
        Ok(serde_json::to_value(self.to_exact_toml())?)
    }

    /// the configuration `save_json` wrote; the defined functions are `config`'s
    fn load_json(value: &serde_json::Value, config: &Self, _version: usize) -> Result<Self> {
        let c: ConfigToml = serde_json::from_value(value.clone())?;
        let loaded = Self::from_exact_toml(&c, config.df.clone())?;
        loaded.check_loaded()?;
        Ok(loaded)
    }
}
