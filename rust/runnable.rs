use anyhow::{anyhow, Result};
use std::borrow::Cow;
use std::collections::HashSet;
use std::io::{Read, Write};
use std::rc::Rc;
use wide::{f64x2, f64x4, f64x8};

use crate::mir;

use super::amd::{
    AmdComplexGenerator, AmdSSEGenerator, AmdScalarGenerator, AmdVectorF64x4Generator,
    AmdVectorF64x8Generator,
};
use super::applet::Applet;
use super::arm::{ArmComplexGenerator, ArmGenerator, ArmSimdGenerator};
use super::code::Func;
use super::complexify::Complexifier;
use super::config::{Config, Generated};
use super::downgrade::{downgrade_f32, Kernel};
use super::generator::{Generator, GeneratorType};
use super::machine::MachineCode;
use super::matrix::{combine_matrixes, Matrix};
use super::mir::{CompiledMir, Mir, MirKind, MirLibrary};
use super::model::Program;
use super::riscv64::RiscV;
use super::symbol::Loc;
use super::utils::*;

use rayon::prelude::*;

#[derive(Debug, PartialEq, Copy, Clone)]
pub enum CompilerType {
    /// generates bytecode (interpreter).
    ByteCode,
    /// generates code for the detected CPU (default)
    Native,
    /// generates x86-64 (AMD64) code.
    Amd,
    /// generates AVX code for x86-64 architecture.
    AmdAVX,
    /// generates SSE2 code for x86-64 architecture.
    AmdSSE,
    /// generates aarch64 (ARM64) code.
    Arm,
    /// generates riscv64 (RISC V) code.
    RiscV,
    /// debug mode, generates both bytecode and native codes
    /// and compares the outputs.
    Debug,
}

#[repr(C)] // to ensure binary compatibility with Applet
pub struct Application {
    // Applet compatibility
    // Important! The order of these fields is critical and should be
    // the same as the order of Applet fields.
    pub compiled: Option<MachineCode<f64>>,
    pub compiled_simd: Option<MachineCode<f64>>,
    pub use_simd: bool,
    pub use_threads: bool,
    pub config: Config,
    pub params: Vec<f64>,
    pub first_state: usize,
    pub first_obs: usize,
    pub count_states: usize,
    pub count_obs: usize,
    pub count_params: usize,
    // Non-Applet fields
    pub prog: Program,
    pub compiled_fast: Option<MachineCode<f64>>,
    pub bytecode: CompiledMir,
    pub can_fast: bool,
    pub reals: HashSet<Loc>,
    pub first_param: usize,
    pub first_diff: usize,
    pub count_diffs: usize,
    /// Set by `complexify`: `save` writes the complexified MIR instead of `MirKind::Original`.
    pub save_complexified: bool,
    /// The application's MIRs (`MirKind`): the shared MIR (`bytecode.mir`), and the copies some
    /// kernels or `save` take instead
    pub mirs: MirLibrary,
}

impl Application {
    pub fn new(mut prog: Program, reals: HashSet<Loc>) -> Result<Application> {
        /*
         * Stop-gap measure. A better solution would be to add `times_real`,
         * `divide_real`, and `load_param_real` to generators.
         */
        if !reals.is_empty() {
            prog.builder.config.set_fast_complex(false);
        }

        let mut mir = Mir::new(prog.config().clone());
        prog.builder.compile_mir(&mut mir)?;
        let mirs = prog.builder.optimize_mir(&mut mir)?;
        Self::with_mir(prog, reals, mir, mirs)
    }

    /// The application of `mir`, the shared MIR, and `mirs`, the kernels' copies
    /// (`Builder::prepare_kernel_mirs`): a complex application's MIRs are complexified (but
    /// `MirKind::FastComplex`), and its MIR before complexification kept (`MirKind::Original`).
    pub fn with_mir(
        mut prog: Program,
        reals: HashSet<Loc>,
        mut mir: Mir,
        mut mirs: MirLibrary,
    ) -> Result<Application> {
        let first_state = 0;
        let first_param = 0;
        let first_obs = first_state + prog.count_states;
        let first_diff = first_obs + prog.count_obs;

        let count_states = prog.count_states;
        let count_params = prog.count_params;
        let count_obs = prog.count_obs;
        let count_diffs = prog.count_diffs;

        let params = vec![0.0; count_params + 1];

        let config = prog.config().clone();
        let compiled: Option<MachineCode<f64>>;

        if config.is_complex() {
            let complexified = Complexifier::new(&reals, config.clone()).complexify(&mir)?;

            // stable_math appends its constants (`mir.consts` starts as a copy of these)
            if complexified.consts.len() > prog.builder.consts.len() {
                prog.builder.consts = complexified.consts.clone();
            }

            if let Some(wide) = mirs.remove(MirKind::Wide) {
                let wide = Complexifier::new(&reals, config.clone()).complexify(&wide)?;
                mirs.insert(MirKind::Wide, wide);
            }

            prog.builder.inline_math(&complexified, &mut mirs)?;

            // `inline_math_all`: the functions are real MIR, so the scalar kernel is, too
            let math = if config.fast_complex() && mirs.contains(MirKind::MathShared) {
                Self::compile_scalar(&config, &mirs, &complexified, &mut prog)?
            } else {
                None
            };

            if math.is_some() {
                compiled = math;
                mirs.remove(MirKind::FastComplex);
            } else if config.fast_complex() && mir.check_gens(&config, Generated::Scalar).is_err() {
                // registers only a SIMD generator can encode (hand-made MIR): the bytecode
                // runs the scalar calls
                compiled = None;
                mirs.remove(MirKind::FastComplex);
            } else if config.fast_complex() {
                // `promote`: from its own MIR, bridged with all its generator's registers; if that
                // fails, from the common MIR
                compiled = match mirs
                    .get(MirKind::FastComplex)
                    .and_then(|m| Self::compile_ty(&config, m, &mut prog).ok().flatten())
                {
                    Some(c) => Some(c),
                    None => {
                        mirs.remove(MirKind::FastComplex);
                        Self::compile_ty(&config, &mir, &mut prog)?
                    }
                };
            } else {
                compiled = Self::compile_scalar(&config, &mirs, &complexified, &mut prog)?;
            }

            mirs.insert(MirKind::Original, mir);
            mir = complexified;
        } else {
            prog.builder.inline_math(&mir, &mut mirs)?;
            compiled = Self::compile_scalar(&config, &mirs, &mir, &mut prog)?;
        }

        let use_simd = config.use_simd() && prog.count_loops == 0;
        let use_threads = config.use_threads();

        let can_fast = config.may_fast()
            && (count_states <= 4 || (count_states <= 8 && !config.is_window()))
            && count_params == 0
            && count_obs == 1
            && count_diffs == 0;

        // the interpreter shares the shared MIR (`inline_math_all`: the one with the math functions)
        mirs.insert(MirKind::Shared, mir);
        let interpreted = mirs
            .get_rc(MirKind::MathShared)
            .or_else(|| mirs.get_rc(MirKind::Shared))
            .unwrap();
        let bytecode = Self::compile_bytecode(interpreted, &mut prog)?;

        let verify = config.verify();
        let mut app = Application {
            prog,
            compiled,
            compiled_simd: None,
            compiled_fast: None,
            bytecode,
            params,
            use_simd,
            use_threads,
            can_fast,
            first_state,
            first_param,
            first_obs,
            first_diff,
            count_states,
            count_params,
            count_obs,
            count_diffs,
            config,
            reals,
            save_complexified: false,
            mirs,
        };
        if verify {
            app.check_verified()?;
        }
        Ok(app)
    }

    /// Verifies every kernel of the application (`verify`): the scalar kernel, and the SIMD and
    /// fast kernels, compiled first if they are not yet. One report per kernel the application
    /// has; none for an application without machine code (`ty="bytecode"`).
    #[cfg(feature = "disasm")]
    pub fn verify_all(&mut self) -> Result<Vec<crate::disasm::verify::Report>> {
        if self.machine_arch().is_err() {
            return Ok(Vec::new());
        }
        self.prepare_simd();
        self.prepare_fast();
        let mut reports = Vec::new();
        for (kernel, present) in [
            ("scalar", self.compiled.as_ref().is_some_and(|c| c.size > 0)),
            (
                "simd",
                self.compiled_simd.as_ref().is_some_and(|c| c.size > 0),
            ),
            (
                "fast",
                self.compiled_fast.as_ref().is_some_and(|c| c.size > 0),
            ),
        ] {
            if present {
                reports.push(self.verify(kernel)?);
            }
        }
        Ok(reports)
    }

    /// `Config::verify`: `verify_all`, and an error if a kernel has errors (the reports in the
    /// message). For test-suite runs: `SYMJIT_VERIFY_LOG=<file>` appends every report to the
    /// file, `SYMJIT_VERIFY_LISTING` adds a failing kernel's listing to the error.
    #[cfg(feature = "disasm")]
    fn check_verified(&mut self) -> Result<()> {
        let reports = self.verify_all()?;
        if let Ok(path) = std::env::var("SYMJIT_VERIFY_LOG") {
            use std::io::Write as _;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
            {
                // one write (O_APPEND): the reports of tests running in parallel do not interleave
                let text: String = reports.iter().map(|r| r.to_string()).collect();
                let _ = f.write_all(text.as_bytes());
            }
        }
        let mut failed = String::new();
        for report in reports.iter().filter(|r| r.has_errors()) {
            failed.push_str(&report.to_string());
            if std::env::var("SYMJIT_VERIFY_LISTING").is_ok() {
                let opts = crate::disasm::DisassemblerOptions::new();
                failed.push_str(&self.disassemble(&report.kernel, &opts)?);
            }
        }
        if failed.is_empty() {
            Ok(())
        } else {
            Err(anyhow!("the register verifier found errors:\n{failed}"))
        }
    }

    #[cfg(not(feature = "disasm"))]
    fn check_verified(&mut self) -> Result<()> {
        Err(anyhow!(
            "`verify` needs the register verifier (cargo feature `disasm`), which this symjit is built without"
        ))
    }

    /// The scalar kernel (but the fast-complex one): from the wide MIR on AArch64 and RISC-V
    /// (`Config::uses_wide_mir`), else, or if that fails, from `mir`; none if `mir` has registers
    /// only a SIMD generator can encode (hand-made MIR, e.g. pacrunner's AVX-512 kernels): the
    /// bytecode runs the scalar calls
    fn compile_scalar(
        config: &Config,
        mirs: &MirLibrary,
        mir: &Mir,
        prog: &mut Program,
    ) -> Result<Option<MachineCode<f64>>> {
        let wide = config.uses_wide_mir(Generated::Scalar);
        for (kind, takes) in [
            (MirKind::MathWide, wide),
            (MirKind::MathShared, true),
            (MirKind::Wide, wide),
        ] {
            let compiled = mirs
                .get(kind)
                .filter(|m| takes && m.check_gens(config, Generated::Scalar).is_ok())
                .and_then(|m| Self::compile_ty(config, m, prog).ok().flatten());
            if compiled.is_some() {
                return Ok(compiled);
            }
        }
        if mir.check_gens(config, Generated::Scalar).is_err() {
            return Ok(None);
        }
        Self::compile_ty(config, mir, prog)
    }

    fn compile_ty(
        config: &Config,
        mir: &Mir,
        prog: &mut Program,
    ) -> Result<Option<MachineCode<f64>>> {
        let compiled = match config.compiler_type() {
            CompilerType::AmdAVX => Some(Self::compile_avx(mir, prog)?),
            CompilerType::AmdSSE => Some(Self::compile_sse(mir, prog)?),
            CompilerType::Arm => Some(Self::compile_arm(mir, prog)?),
            CompilerType::RiscV => Some(Self::compile_riscv(mir, prog)?),
            CompilerType::ByteCode => None,
            CompilerType::Debug => {
                println!("`ty = debug` is deprecated");
                None
            }
            _ => return Err(anyhow!("unrecognized `ty`")),
        };

        Ok(compiled)
    }

    pub fn seal(self) -> Result<Applet> {
        Applet::new(self)
    }

    pub fn as_applet(&self) -> &Applet {
        unsafe { std::mem::transmute(self) }
    }

    /// Makes `save` write the complexified MIR (and sets `fast_complex = false`). Every complex
    /// application's bytecode holds the complexified MIR, whether its machine code was compiled
    /// from it or (`fast_complex`) from the complex MIR. A saved complexified application cannot be
    /// loaded back (`load` refuses it); it is for readers of the MIR. `original` keeps the MIR
    /// before complexification (`dump(.., "json")`).
    pub fn complexify(&mut self) -> Result<()> {
        if self.config.is_complex() {
            self.config.set_fast_complex(false);
            self.save_complexified = true;
        }
        Ok(())
    }

    /********************* compile_* functions *************************/

    fn compile<G: Generator>(
        mir: &Mir,
        prog: &mut Program,
        mut generator: G,
        size: usize,
        arch: &str,
        lanes: usize,
    ) -> Result<MachineCode<f64>> {
        let stack_limit = prog.config().stack_limit();
        if prog.builder.stack_of(mir) >= stack_limit * std::mem::size_of::<f64>() {
            return Err(anyhow!(
                "Cannot compile due to reaching the stack limit (= {}). Consider increasing the increasing the limit using `Config.set_stack_limit`.",
                stack_limit
            ));
        }

        let mem: Vec<f64> = vec![0.0; size];
        prog.builder.compile_from_mir(
            mir,
            &mut generator,
            prog.count_states,
            prog.count_obs,
            prog.count_params,
        )?;

        let labels = generator.take_labels();
        let mut code = MachineCode::new(
            Self::runnable_arch(prog.config(), arch),
            generator.bytes(),
            mem,
            false,
            lanes,
            prog.config().huge(),
        );
        code.set_labels(labels);
        Ok(code)
    }

    /// the architecture `MachineCode` checks the host against: `arch`, unless the code needs CPU
    /// features the host lacks (`Config::avx512`), then one no host matches (calling it is an error)
    fn runnable_arch<'a>(config: &Config, arch: &'a str) -> &'a str {
        if config.runs_on_host() {
            arch
        } else {
            "x86_64-avx512"
        }
    }

    fn compile_fast<G: Generator>(
        mir: &Mir,
        prog: &mut Program,
        mut generator: G,
        idx_ret: u32,
        arch: &str,
    ) -> Result<MachineCode<f64>> {
        let mem: Vec<f64> = Vec::new();
        prog.builder.compile_fast_from_mir(
            mir,
            &mut generator,
            prog.count_states,
            prog.count_obs,
            idx_ret as i32,
        )?;

        let labels = generator.take_labels();
        let mut code = MachineCode::new(
            Self::runnable_arch(prog.config(), arch),
            generator.bytes(),
            mem,
            true,
            1,
            prog.config().huge(),
        );
        code.set_labels(labels);
        Ok(code)
    }

    fn compile_bytecode(mir: Rc<Mir>, prog: &mut Program) -> Result<CompiledMir> {
        let mem: Vec<f64> = vec![0.0; prog.mem_size()];
        let stack: Vec<f64> = vec![0.0; prog.builder.stack_of(&mir)];

        Ok(CompiledMir::new(mir, mem, stack))
    }

    /// Whether the scalar kernel of `mir` is the fast-complex one (a complex value per register): not of a
    /// complexified MIR, which has real operations (`inline_math_all`)
    fn is_fast_complex(config: &Config, mir: &Mir) -> bool {
        config.is_complex() && config.fast_complex() && !mir.code.is_complexified
    }

    fn compile_sse(mir: &Mir, prog: &mut Program) -> Result<MachineCode<f64>> {
        mir.check_gens(prog.config(), Generated::Scalar)?;
        Self::compile::<AmdSSEGenerator>(
            mir,
            prog,
            AmdSSEGenerator::new(prog.config().clone()),
            prog.mem_size(),
            "x86_64",
            1,
        )
    }

    fn compile_avx(mir: &Mir, prog: &mut Program) -> Result<MachineCode<f64>> {
        mir.check_gens(prog.config(), Generated::Scalar)?;
        if Self::is_fast_complex(prog.config(), mir) {
            Self::compile::<AmdComplexGenerator>(
                mir,
                prog,
                AmdComplexGenerator::new(prog.config().clone()),
                prog.mem_size(),
                "x86_64",
                1,
            )
        } else {
            Self::compile::<AmdScalarGenerator>(
                mir,
                prog,
                AmdScalarGenerator::new(prog.config().clone()),
                prog.mem_size(),
                "x86_64",
                1,
            )
        }
    }

    fn compile_avx_simd(mir: &Mir, prog: &mut Program) -> Result<MachineCode<f64>> {
        let stack_size = prog.builder.stack_of(mir);
        let stack_limit = prog.config().stack_limit();
        let is_complex = prog.config().is_complex();

        let p = if stack_size * std::mem::size_of::<f64x8>() <= stack_limit
            && prog.config().use_simd512()
        {
            GeneratorType::AmdVectorF64x8(is_complex)
        } else if stack_size * std::mem::size_of::<f64x4>() <= stack_limit
            && prog.config().use_simd()
        {
            GeneratorType::AmdVectorF64x4(is_complex)
        } else {
            GeneratorType::AmdScalar(is_complex)
        };

        match p {
            GeneratorType::AmdVectorF64x8(_) => {
                mir.check_gens(prog.config(), Generated::SimdF64x8)?
            }
            GeneratorType::AmdVectorF64x4(_) => {
                mir.check_gens(prog.config(), Generated::SimdF64x4)?
            }
            _ => {}
        }

        match p {
            GeneratorType::AmdVectorF64x8(_) => Self::compile::<AmdVectorF64x8Generator>(
                mir,
                prog,
                AmdVectorF64x8Generator::new(prog.config().clone()),
                prog.mem_size() * 8,
                "x86_64",
                8,
            ),
            GeneratorType::AmdVectorF64x4(_) => Self::compile::<AmdVectorF64x4Generator>(
                mir,
                prog,
                AmdVectorF64x4Generator::new(prog.config().clone()),
                prog.mem_size() * 4,
                "x86_64",
                4,
            ),
            _ => Err(anyhow!(
                "Cannot use SIMD (f64x4) due to the stack limit (= {}).",
                stack_limit
            )),
        }
    }

    fn compile_arm(mir: &Mir, prog: &mut Program) -> Result<MachineCode<f64>> {
        mir.check_gens(prog.config(), Generated::Scalar)?;
        if Self::is_fast_complex(prog.config(), mir) {
            Self::compile::<ArmComplexGenerator>(
                mir,
                prog,
                ArmComplexGenerator::new(prog.config().clone()),
                prog.mem_size(),
                "aarch64",
                1,
            )
        } else {
            Self::compile::<ArmGenerator>(
                mir,
                prog,
                ArmGenerator::new(prog.config().clone()),
                prog.mem_size(),
                "aarch64",
                1,
            )
        }
    }

    fn compile_arm_simd(mir: &Mir, prog: &mut Program) -> Result<MachineCode<f64>> {
        let stack_size = prog.builder.stack_of(mir);
        let stack_limit = prog.config().stack_limit();

        if prog.config().use_simd() {
            mir.check_gens(prog.config(), Generated::SimdF64x2)?;
            if stack_size * std::mem::size_of::<f64x2>() <= stack_limit {
                return Self::compile::<ArmSimdGenerator>(
                    mir,
                    prog,
                    ArmSimdGenerator::new(prog.config().clone()),
                    prog.mem_size() * 2,
                    "aarch64",
                    2,
                );
            } else {
                eprintln!(
                    "SIMD (f64x2) request downgraded to scalar f64 due to the stack limit (= {}).",
                    stack_limit
                )
            }
        }

        Err(anyhow!(
            "Cannot use SIMD (f64x2) due to the stack limit (= {}).",
            stack_limit
        ))
    }

    fn compile_riscv(mir: &Mir, prog: &mut Program) -> Result<MachineCode<f64>> {
        mir.check_gens(prog.config(), Generated::Scalar)?;
        Self::compile::<RiscV>(
            mir,
            prog,
            RiscV::new(prog.config().clone()),
            prog.mem_size(),
            "riscv64",
            1,
        )
    }

    fn compile_amd_fast(mir: &Mir, prog: &mut Program, idx_ret: u32) -> Result<MachineCode<f64>> {
        mir.check_gens(prog.config(), Generated::Fast)?;
        if prog.config().has_avx() {
            Self::compile_fast(
                mir,
                prog,
                AmdScalarGenerator::new(prog.config().clone()),
                idx_ret,
                "x86_64",
            )
        } else {
            Self::compile_fast(
                mir,
                prog,
                AmdSSEGenerator::new(prog.config().clone()),
                idx_ret,
                "x86_64",
            )
        }
    }

    fn compile_arm_fast(mir: &Mir, prog: &mut Program, idx_ret: u32) -> Result<MachineCode<f64>> {
        mir.check_gens(prog.config(), Generated::Fast)?;
        Self::compile_fast(
            mir,
            prog,
            ArmGenerator::new(prog.config().clone()),
            idx_ret,
            "aarch64",
        )
    }

    fn compile_riscv_fast(mir: &Mir, prog: &mut Program, idx_ret: u32) -> Result<MachineCode<f64>> {
        mir.check_gens(prog.config(), Generated::Fast)?;
        Self::compile_fast(
            mir,
            prog,
            RiscV::new(prog.config().clone()),
            idx_ret,
            "riscv64",
        )
    }

    /**********************************************************/

    #[inline]
    pub fn exec(&mut self) {
        if let Some(compiled) = &mut self.compiled {
            compiled.exec(&self.params[..])
        } else {
            self.bytecode.exec(&self.params[..]);
        }
    }

    pub fn exec_callable(&mut self, xx: &[f64]) -> f64 {
        if let Some(compiled) = &mut self.compiled {
            let mem = compiled.mem_mut();
            mem[self.first_state..self.first_state + self.count_states].copy_from_slice(xx);
            compiled.exec(&self.params[..]);
            compiled.mem()[self.first_obs]
        } else {
            let mem = self.bytecode.mem_mut();
            mem[self.first_state..self.first_state + self.count_states].copy_from_slice(xx);
            self.bytecode.exec(&self.params[..]);
            self.bytecode.mem()[self.first_obs]
        }
    }

    pub fn prepare_simd(&mut self) {
        // SIMD compilation is lazy!
        // A SIMD kernel calls the SIMD kernels of the applets it calls (`_simd_<name>_`):
        // without one (e.g. an applet sealed from `Compiler::compile`, which does not
        // prepare SIMD), it stays scalar, as when its compilation fails.
        let applets_have_simd = self.config.df.as_ref().is_none_or(|df| {
            df.funcs
                .values()
                .all(|f| !matches!(f, Func::App(app) if app.simd_kernel().is_none()))
        });
        if self.compiled_simd.is_none() && self.use_simd && applets_have_simd {
            let compile: Option<fn(&Mir, &mut Program) -> Result<MachineCode<f64>>> =
                if self.config.has_avx() {
                    Some(Self::compile_avx_simd)
                } else if self.config.is_arm64() {
                    Some(Self::compile_arm_simd)
                } else {
                    None
                };
            if let Some(compile) = compile {
                // from the wide MIR (with its stack: the AVX-512 kernel, a NEON one); if it
                // cannot be built (e.g. its stack is over the limit, or the AVX2 kernel is
                // chosen), from the common MIR
                // (`inline_math`: first the MIRs with the math functions)
                self.compiled_simd = [
                    MirKind::MathSimd,
                    MirKind::MathShared,
                    MirKind::Wide,
                    MirKind::Shared,
                ]
                .into_iter()
                .filter_map(|kind| self.mirs.get(kind))
                .find_map(|mir| compile(mir, &mut self.prog).ok());
            }
        };
    }

    pub fn prepare_fast(&mut self) {
        // fast func compilation is lazy!
        if self.compiled_fast.is_none() && self.can_fast {
            let mir = self
                .mirs
                .get(MirKind::MathShared)
                .unwrap_or(self.mirs.shared());
            if self.config.is_amd64() {
                self.compiled_fast = Self::compile_amd_fast(
                    mir,
                    &mut self.prog,
                    self.first_obs as u32,
                )
                .ok();
            } else if self.config.is_arm64() {
                self.compiled_fast = Self::compile_arm_fast(
                    mir,
                    &mut self.prog,
                    self.first_obs as u32,
                )
                .ok();
            } else if self.config.is_riscv64() {
                self.compiled_fast = Self::compile_riscv_fast(
                    mir,
                    &mut self.prog,
                    self.first_obs as u32,
                )
                .ok();
            }
        };
    }

    pub fn get_fast(&mut self) -> Option<CompiledFunc<f64>> {
        self.prepare_fast();
        self.compiled_fast.as_ref().map(|c| c.func())
    }

    pub fn exec_vectorized(&mut self, states: &mut Matrix, obs: &mut Matrix) {
        // An ODE model (`count_diffs > 0`, JSON models with `odes`) writes its derivatives after
        // the observables, past the stack frame of the indirect kernels, which hold only the
        // states and observables: it would corrupt the stack. Its vectorized form is not supported.
        assert!(
            self.count_diffs == 0,
            "vectorized calls of ODE models are not supported"
        );

        // Kernels in the Symbolica convention (`symbolica`, the default) read a row index of 0 as
        // a direct call, and others as rows of their own interleaved layout: the indirect calls
        // below (`exec_single`) would pass a null memory pointer for row 0 and read the wrong
        // values for the others. Each point through the direct entry.
        if self.config.symbolica() {
            self.exec_vectorized_simple(states, obs);
            return;
        }

        if let Some(compiled) = &self.compiled {
            if !compiled.support_indirect() {
                self.exec_vectorized_simple(states, obs);
                return;
            }

            self.prepare_simd();

            if let Some(simd) = &self.compiled_simd {
                self.exec_vectorized_simd(states, obs, self.use_threads, simd.count_lanes());
            } else {
                self.exec_vectorized_scalar(states, obs, self.use_threads);
            }
        } else {
            // no scalar kernel: `ty = "bytecode"`, or a loaded MIR whose registers only a SIMD
            // generator can encode (`Mir::check_gens`; pacrunner's AVX-512 kernels). A SIMD
            // kernel, if any, takes the full groups of lanes, the bytecode interpreter the rest
            self.prepare_simd();
            if let Some(lanes) = self.compiled_simd.as_ref().map(|g| g.count_lanes()) {
                self.exec_vectorized_simd_bytecode(states, obs, lanes);
            } else {
                self.exec_vectorized_simple(states, obs);
            }
        }
    }

    /// The SIMD kernel on each group of `l` points, the bytecode on the points left (fewer than
    /// `l` at the end, or a group whose lanes take different sides of a branch): for an
    /// application without a scalar kernel.
    fn exec_vectorized_simd_bytecode(&mut self, states: &mut Matrix, obs: &mut Matrix, l: usize) {
        assert!(states.vecsize == obs.vecsize);
        let n = states.vecsize;
        let params = self.params.clone();
        let mut v = combine_matrixes(states, obs);
        let f_simd = self.compiled_simd.as_ref().unwrap().func();

        let mut rest: Vec<usize> = (l * (n / l)..n).collect();
        for t in (0..n / l).map(|k| k * l) {
            if Self::exec_single(t, &v, &params, f_simd) != 0 {
                rest.extend(t..t + l);
            }
        }

        for t in rest {
            let mem = self.bytecode.mem_mut();
            for i in 0..self.count_states {
                mem[self.first_state + i] = v.get(i, t);
            }
            self.bytecode.exec(&params);
            let mem = self.bytecode.mem_mut();
            for i in 0..self.count_obs {
                let x = mem[self.first_obs + i];
                v.set(self.count_states + i, t, x);
            }
        }
    }

    pub fn exec_vectorized_simple(&mut self, states: &Matrix, obs: &mut Matrix) {
        assert!(states.vecsize == obs.vecsize);
        let n = states.vecsize;
        let params = &self.params[..];

        if let Some(compiled) = &mut self.compiled {
            for t in 0..n {
                {
                    let mem = compiled.mem_mut();
                    for i in 0..self.count_states {
                        mem[self.first_state + i] = states.get(i, t);
                    }
                }

                compiled.exec(params);

                {
                    let mem = compiled.mem_mut();
                    for i in 0..self.count_obs {
                        obs.set(i, t, mem[self.first_obs + i]);
                    }
                }
            }
        } else {
            for t in 0..n {
                {
                    let mem = self.bytecode.mem_mut();
                    for i in 0..self.count_states {
                        mem[self.first_state + i] = states.get(i, t);
                    }
                }

                self.bytecode.exec(params);

                {
                    let mem = self.bytecode.mem_mut();
                    for i in 0..self.count_obs {
                        obs.set(i, t, mem[self.first_obs + i]);
                    }
                }
            }
        }
    }

    fn exec_single(t: usize, v: &Matrix, params: &[f64], f: CompiledFunc<f64>) -> i32 {
        let p = v.p.as_ptr();
        f(std::ptr::null(), p, t, params.as_ptr())
    }

    /// Runs the SIMD kernel `f_simd` on the `l` points from `t`; when it does not finish (its
    /// lanes take different sides of a branch, `Generator::branch_if`, and it returns
    /// non-zero), the scalar kernel `f` computes the points one at a time.
    fn exec_simd_row(
        t: usize,
        l: usize,
        v: &Matrix,
        params: &[f64],
        f_simd: CompiledFunc<f64>,
        f: CompiledFunc<f64>,
    ) {
        if Self::exec_single(t, v, params, f_simd) != 0 {
            for i in t..t + l {
                Self::exec_single(i, v, params, f);
            }
        }
    }

    pub fn exec_vectorized_scalar(&mut self, states: &mut Matrix, obs: &mut Matrix, threads: bool) {
        if let Some(compiled) = &mut self.compiled {
            assert!(states.vecsize == obs.vecsize);
            let n = states.vecsize;
            let f = compiled.func();
            let params = &self.params[..];
            let v = combine_matrixes(states, obs);

            if threads {
                (0..n).into_par_iter().for_each(|t| {
                    Self::exec_single(t, &v, params, f);
                });
            } else {
                (0..n).for_each(|t| {
                    Self::exec_single(t, &v, params, f);
                });
            }
        }
    }

    pub fn exec_vectorized_simd(
        &mut self,
        states: &mut Matrix,
        obs: &mut Matrix,
        threads: bool,
        l: usize,
    ) {
        if let Some(compiled) = &mut self.compiled {
            assert!(states.vecsize == obs.vecsize);
            let n = states.vecsize;
            let params = &self.params[..];
            let n0 = l * (n / l);
            let v = combine_matrixes(states, obs);

            let f = compiled.func();

            if let Some(g) = &mut self.compiled_simd {
                let f_simd = g.func();
                if threads {
                    (0..n / l)
                        .into_par_iter()
                        .for_each(|t| Self::exec_simd_row(t * l, l, &v, params, f_simd, f));
                } else {
                    (0..n / l).for_each(|t| Self::exec_simd_row(t * l, l, &v, params, f_simd, f));
                }
            }

            if threads {
                (n0..n).into_par_iter().for_each(|t| {
                    Self::exec_single(t, &v, params, f);
                });
            } else {
                (n0..n).for_each(|t| {
                    Self::exec_single(t, &v, params, f);
                });
            }
        }
    }

    /// this application as JSON (mir/json.rs) with `mir` as its MIR, in the file `name`
    fn save_mir_json(&self, name: &str, mir: &Mir) -> bool {
        Self::write_mir_json(name, &self.prog, self.prepared_mask(), mir, &self.reals, None)
    }

    /// The wide MIR (`MirKind::Wide`: `promote` or `dag` with the registers of the AVX-512 kernel on
    /// x86-64, of every kernel but the fast one on AArch64 and RISC-V) as a "symjit-application"
    /// file: `builder.count_stack` is the wide MIR's own stack, `pool` is "wide", `mir.complexified`
    /// is set for a complex application (the wide MIR is complexified as the kernels take it). For
    /// readers outside symjit (e.g. fragments spliced into a kernel for a machine with 30 registers);
    /// `from_json` refuses it.
    fn save_wide_json(&self, name: &str) -> bool {
        let Some(wide) = self.mirs.get(MirKind::Wide) else {
            eprintln!(
                "json-wide: the application has no wide MIR (it needs `promote` or `dag`, and \
                 AVX-512 (`enable_simd512`) on x86-64, or AArch64 or RISC-V)"
            );
            return false;
        };
        Self::write_mir_json(name, &self.prog, self.prepared_mask(), wide, &self.reals, Some("wide"))
    }

    /// `mir` as a "symjit-application" file, with its own stack (`Builder::stack_of`)
    fn write_mir_json(
        name: &str,
        prog: &Program,
        mask: usize,
        mir: &Mir,
        reals: &HashSet<Loc>,
        pool: Option<&str>,
    ) -> bool {
        let text = mir::json::application_to_json(
            prog,
            mask,
            mir,
            reals,
            Self::PRODUCER,
            &Self::call_table(prog),
        )
        .and_then(|mut value| {
            value["program"]["builder"]["count_stack"] = prog.builder.stack_of(mir).into();
            if let Some(pool) = pool {
                value["pool"] = pool.into();
            }
            Ok(serde_json::to_string(&value)?)
        });
        match text {
            Ok(text) => std::fs::write(name, text).is_ok(),
            Err(_) => false,
        }
    }

    pub fn dump(&mut self, name: &str, what: &str) -> bool {
        if what.starts_with("asm-") || what.starts_with("listing-") || what.starts_with("verify-") {
            return self.dump_listing(name, what);
        }
        match what {
            "scalar" => {
                if let Some(f) = &self.compiled {
                    f.dump(name);
                    true
                } else {
                    false
                }
            }
            "simd" => {
                self.prepare_simd();

                if let Some(f) = &self.compiled_simd {
                    f.dump(name);
                    true
                } else {
                    false
                }
            }
            "fast" => {
                self.prepare_fast();

                if let Some(f) = &self.compiled_fast {
                    f.dump(name);
                    true
                } else {
                    false
                }
            }
            "bytecode" => {
                self.bytecode.dump(name);
                true
            }
            "bytecode-wide" => match self.mirs.get(MirKind::Wide) {
                // the wide MIR (`save_wide_json`) as `bytecode` lists the MIR
                Some(wide) => std::fs::write(name, format!("#! bytecode (wide)\n{:?}", wide)).is_ok(),
                None => {
                    eprintln!("bytecode-wide: the application has no wide MIR");
                    false
                }
            },
            "json-wide" => self.save_wide_json(name),
            "stats" => {
                let size = if let Some(f) = &self.compiled {
                    f.as_machine().unwrap().size
                } else {
                    0
                };
                self.bytecode.mir.print_stats(name, size);
                true
            }
            "json" => {
                // the MIR before complexification; a real application has only one
                let mir = [MirKind::Saved, MirKind::Original, MirKind::Shared]
                    .into_iter()
                    .find_map(|kind| self.mirs.get(kind))
                    .unwrap();
                self.save_mir_json(name, mir)
            }
            "json-complex" => {
                // the MIR of real operations the native code runs: complexified for a complex
                // application, the only MIR of a real one; in compress mode with `promote`, before
                // the bridge pass (`MirKind::Saved`: its lowered `SaveArgs` are never saved)
                if let Some(saved) = self.mirs.get(MirKind::Saved) {
                    match self.complexified_if(saved, true) {
                        Ok(mir) => self.save_mir_json(name, &mir),
                        Err(e) => {
                            eprintln!("{what}: {e}");
                            false
                        }
                    }
                } else {
                    self.save_mir_json(name, self.mirs.shared())
                }
            }
            "scalar-f32" | "simd-f32" => {
                let kernel = if what == "simd-f32" {
                    Kernel::Simd
                } else {
                    Kernel::Scalar
                };
                match self.downgrade_f32(kernel) {
                    Ok(code) => std::fs::write(name, code).is_ok(),
                    Err(e) => {
                        eprintln!("{what}: {e}");
                        false
                    }
                }
            }
            _ => false,
        }
    }

    /// A kernel ("scalar", "simd" or "fast", or the f32 twin of the scalar or SIMD kernel, "scalar-f32"
    /// or "simd-f32", as `downgrade_f32` makes it) of the compiled application as text, by the
    /// disassembler (`crate::disasm`, cargo feature `disasm`), as `opts` asks: by default a listing
    /// with each instruction's offset and bytes; `asm`, assembler input that GNU `as` assembles back to
    /// the kernel's bytes; `body`, only the code between the prologue and the epilogue; label prefixes,
    /// the data area alone, ... (`DisassemblerOptions`). The kernel is the one this application runs
    /// (x86-64, aarch64 or riscv64, as compiled); the SIMD and fast kernels are compiled first if they
    /// are not yet. Nothing else is affected: the disassembler only reads the finished machine code and
    /// its labels (`MachineCode::labels`).
    #[cfg(feature = "disasm")]
    pub fn disassemble(
        &mut self,
        kernel: &str,
        opts: &crate::disasm::DisassemblerOptions,
    ) -> Result<String> {
        let arch = self.machine_arch()?;
        if let Some(base) = kernel.strip_suffix("-f32") {
            let k = match base {
                "scalar" => Kernel::Scalar,
                "simd" => Kernel::Simd,
                _ => {
                    return Err(anyhow!(
                        "unknown kernel `{kernel}` (scalar-f32 or simd-f32)"
                    ))
                }
            };
            let code = self.downgrade_f32(k)?;
            let m = match k {
                Kernel::Scalar => self.compiled.as_ref(),
                Kernel::Simd => self.compiled_simd.as_ref(),
            }
            .ok_or_else(|| anyhow!("no compiled {k:?} kernel"))?;
            // the same lengths and offsets as the f64 kernel: its labels
            return crate::disasm::listing(arch, kernel, &code, m.labels(), opts);
        }
        let code = match kernel {
            "scalar" => self.compiled.as_ref(),
            "simd" => {
                self.prepare_simd();
                self.compiled_simd.as_ref()
            }
            "fast" => {
                self.prepare_fast();
                self.compiled_fast.as_ref()
            }
            _ => {
                return Err(anyhow!(
                    "unknown kernel `{kernel}` (scalar, simd, fast, scalar-f32 or simd-f32)"
                ));
            }
        }
        .filter(|c| c.size > 0)
        .ok_or_else(|| anyhow!("the application has no {kernel} kernel"))?;
        crate::disasm::listing(arch, kernel, code.machine_code(), code.labels(), opts)
    }

    /// Verifies a compiled kernel ("scalar", "simd" or "fast"; `crate::disasm::verify`): a
    /// data-flow check of its machine code that finds reads of registers and memory slots that
    /// hold no value (a clobbered scratch register), outputs not written (errors) and dead stores
    /// (warnings). The SIMD and fast kernels are compiled first if they are not yet.
    #[cfg(feature = "disasm")]
    pub fn verify(&mut self, kernel: &str) -> Result<crate::disasm::verify::Report> {
        self.verify_code(kernel, None)
    }

    /// `verify` on `code` (`None`: the kernel's own bytes) as if it were the kernel's: with its
    /// labels, slots and calls. For testing the verifier on altered kernels.
    #[cfg(feature = "disasm")]
    pub fn verify_code(
        &mut self,
        kernel: &str,
        code: Option<&[u8]>,
    ) -> Result<crate::disasm::verify::Report> {
        use crate::disasm::verify::{verify, Conv, Frame};
        use crate::mir::Instruction;
        use crate::utils::Compiled;

        let arch = self.machine_arch()?;
        let machine = match kernel {
            "scalar" => self.compiled.as_ref(),
            "simd" => {
                self.prepare_simd();
                self.compiled_simd.as_ref()
            }
            "fast" => {
                self.prepare_fast();
                self.compiled_fast.as_ref()
            }
            _ => return Err(anyhow!("unknown kernel `{kernel}` (scalar, simd or fast)")),
        }
        .filter(|c| c.size > 0)
        .ok_or_else(|| anyhow!("the application has no {kernel} kernel"))?;

        let config = self.prog.config();
        let mut calls = std::collections::HashMap::new();
        let mir = self.mirs.shared(); // with every call (`inline_math` replaces some)
        for ins in mir.code.iter() {
            if let Instruction::Call { label, num_args } = ins {
                // as `Mir::rerun` calls it
                let complex = matches!(
                    mir.find_op(&label),
                    Ok(crate::code::Func::UnaryCplx(_) | crate::code::Func::BinaryCplx(_))
                );
                let conv = if complex {
                    Conv::Complex(num_args)
                } else if config.is_external_func(&label) || config.is_kernel_func(&label) {
                    // a complex argument takes two slots (`SymbolTable::slot_size`)
                    Conv::Stack(if config.is_complex() {
                        2 * num_args
                    } else {
                        num_args
                    })
                } else {
                    Conv::Regs(num_args)
                };
                // a recursive call is emitted as `call @self` (`Mir::rerun`): the callee, this
                // kernel, reads its parameters from the argument slots (two each if complex)
                if matches!(
                    mir.find_op(&label),
                    Ok(crate::code::Func::Recursive)
                ) {
                    let n = self.count_params * if config.is_complex() { 2 } else { 1 };
                    calls.insert("@self".to_string(), Conv::Stack(n));
                }
                calls.insert(label.clone(), conv);
            }
        }

        let frame = Frame {
            slot_bytes: 8 * machine.count_lanes(),
            inputs: self.first_state..self.first_state + self.count_states,
            outputs: self.first_obs..self.first_diff + self.count_diffs,
            calls,
        };
        let bytes = code.unwrap_or(machine.machine_code());
        verify(arch, kernel, bytes, machine.labels(), &frame)
    }

    /// `dump(name, "asm-<kernel>[;options]" | "listing-<kernel>[;options]")`: `disassemble`'s text
    /// in the file `name` (`"verify-<kernel>"`: `verify`'s report); the options as `DisassemblerOptions::parse` reads them
    /// (`"asm-simd;body;data=0;code_prefix=.Lk3_"`)
    #[cfg(feature = "disasm")]
    fn dump_listing(&mut self, name: &str, what: &str) -> bool {
        let (head, spec) = what.split_once(';').unwrap_or((what, ""));
        let (form, kernel) = head.split_once('-').unwrap_or((head, ""));
        if form == "verify" {
            // the report as text (the Python `verify`); a kernel the application does not have
            // is a comment, not an error
            let missing = match kernel {
                "scalar" => self.compiled.is_none(),
                "simd" => {
                    self.prepare_simd();
                    self.compiled_simd.as_ref().is_none_or(|c| c.size == 0)
                }
                "fast" => {
                    self.prepare_fast();
                    self.compiled_fast.as_ref().is_none_or(|c| c.size == 0)
                }
                _ => false,
            };
            if missing {
                return std::fs::write(name, format!("# verify: no {kernel} kernel\n")).is_ok();
            }
            return match self.verify(kernel) {
                Ok(report) => std::fs::write(name, report.to_string()).is_ok(),
                Err(e) => {
                    eprintln!("{what}: {e}");
                    false
                }
            };
        }
        let text = crate::disasm::DisassemblerOptions::parse(spec)
            .and_then(|opts| self.disassemble(kernel, &opts.asm(form == "asm")));
        match text {
            Ok(text) => std::fs::write(name, text).is_ok(),
            Err(e) => {
                eprintln!("{what}: {e}");
                false
            }
        }
    }

    #[cfg(not(feature = "disasm"))]
    fn dump_listing(&mut self, _name: &str, what: &str) -> bool {
        eprintln!("{what}: this symjit is built without the disassembler (cargo feature `disasm`)");
        false
    }

    /// The f32 twin of the scalar or the SIMD kernel's machine code (`crate::downgrade`: the
    /// kernel rewritten instruction by instruction, its constants rounded to f32), for x86-64 and
    /// aarch64. The scalar kernel computes in the low half of each 8-byte slot; the SIMD kernel has
    /// twice the lanes and reads packed f32 columns (call it with half the index). Kernels that call
    /// functions, and SIMD kernels that branch on their lanes, are refused; riscv64 has only the
    /// scalar kernel.
    pub fn downgrade_f32(&mut self, kernel: Kernel) -> Result<Vec<u8>> {
        let arch = self.machine_arch()?;

        // their f32 forms need other constants and shifts (23-bit mantissas), which the rewrite
        // cannot see on every architecture (ARM and RISC-V build the constants in registers)
        let exponent_ops = self.mirs.iter().any(|(kind, mir)| {
            // (the inlined math functions; `MathSimd` is not the scalar kernel's)
            mir.has_exponent_ops() && !(kind == MirKind::MathSimd && kernel == Kernel::Scalar)
        });
        if exponent_ops {
            return Err(anyhow!(
                "no f32 kernels with the exponent-field operations (pow2i, getexp, getmant)"
            ));
        }

        if kernel == Kernel::Simd {
            if arch == "riscv64" {
                return Err(anyhow!("riscv64 has only the scalar kernel"));
            }
            self.prepare_simd();
        }

        let m = match kernel {
            Kernel::Scalar => self.compiled.as_ref(),
            Kernel::Simd => self.compiled_simd.as_ref(),
        }
        .ok_or_else(|| anyhow!("no compiled {kernel:?} kernel"))?;

        downgrade_f32(arch, kernel, m.machine_code(), m.labels())
    }

    /// the architecture of the application's machine code (its configuration's, which may be another
    /// than the host's: `ty = "arm"` on x86-64)
    fn machine_arch(&self) -> Result<&'static str> {
        if self.config.is_amd64() {
            Ok("x86_64")
        } else if self.config.is_arm64() {
            Ok("aarch64")
        } else if self.config.is_riscv64() {
            Ok("riscv64")
        } else {
            Err(anyhow!("the application is not compiled to machine code"))
        }
    }

    pub fn dumps(&self) -> Vec<u8> {
        if let Some(f) = &self.compiled {
            f.dumps()
        } else {
            Vec::new()
        }
    }

    pub fn measure(&self, what: &str) -> usize {
        match what {
            "ker-scalar-size" => {
                if let Some(f) = &self.compiled {
                    f.size
                } else {
                    0
                }
            }
            "ker-simd-size" => {
                if let Some(f) = &self.compiled_simd {
                    f.size
                } else {
                    0
                }
            }
            "ker-fast-size" => {
                if let Some(f) = &self.compiled_fast {
                    f.size
                } else {
                    0
                }
            }
            "mir-size" => self.bytecode.mir.code.ip,
            "mir-bytes" => self.bytecode.mir.code.buf.len(),
            "stack-size" => self.prog.builder.stack_of(self.mirs.shared()),
            #[cfg(feature = "async")]
            "async" => 1,
            #[cfg(not(feature = "async"))]
            "async" => 0,
            "version" => {
                let major: usize = env!("CARGO_PKG_VERSION_MAJOR").parse().unwrap_or(99);
                let minor: usize = env!("CARGO_PKG_VERSION_MINOR").parse().unwrap_or(99);
                let patch: usize = env!("CARGO_PKG_VERSION_PATCH").parse().unwrap_or(99);
                major * 10000 + minor * 100 + patch
            }
            _ => 0,
        }
    }

    /************************** save/load ******************************/

    const MAGIC: usize = 0x40568795410d08e9;

    /// The newest version of the saved application (`.sjb`), which `save` writes for a MIR with a
    /// `Select`, `Min` or `Max` (2.31.2, `Mir::needs_new_format`): version 5 with them. Other programs are
    /// saved as version 5, which older libraries read. Version 5 (2.29.5) adds the
    /// library that wrote it (`PRODUCER`) and the kind of every function the program calls
    /// (`Config::call_kind`), which `load` checks against its configuration's functions.
    pub const SJB_VERSION: usize = 6;

    /// The version `save` writes for the other MIRs
    pub const SJB_VERSION_BASE: usize = 5;

    /// The library and version that write saved applications: `symjit 2.29.5`. (The
    /// WebAssembly library writes `symjit-wasm ...`.)
    pub const PRODUCER: &'static str = concat!("symjit ", env!("CARGO_PKG_VERSION"));

    /// The calls of a program with their kinds (`Config::call_kind`), sorted by name: what a
    /// saved application records (version 5).
    fn call_table(prog: &Program) -> Vec<(String, String)> {
        let config = prog.config();
        let mut calls: Vec<(String, String)> = prog
            .builder
            .ft
            .iter()
            .map(|name| (name.clone(), config.call_kind(name).to_string()))
            .collect();
        calls.sort();
        calls
    }

    /// Checks the calls of a loaded program against its configuration's functions (the
    /// `Defuns` of the configuration passed to `load`): every function a saved application calls
    /// must be defined, as the same kind of function it was compiled for (a sliced function
    /// takes its arguments in memory, a plain one in registers: the other kind computes wrong
    /// values). `calls` is the saved table (version 5), or None for older files, which are
    /// checked for undefined functions only.
    fn check_calls(
        prog: &Program,
        calls: Option<&[(String, String)]>,
        producer: &str,
    ) -> Result<()> {
        let config = prog.config();
        let by = if producer.is_empty() {
            String::new()
        } else {
            format!(" (written by {})", producer)
        };

        let Some(calls) = calls else {
            let mut names: Vec<&String> = prog.builder.ft.iter().collect();
            names.sort();
            for name in names {
                if config.call_kind(name) == "undefined" {
                    return Err(anyhow!(
                        "the saved application{} calls `{}`, which is neither a function of symjit nor \
                         defined by the configuration (Defuns)",
                        by,
                        name
                    ));
                }
            }
            return Ok(());
        };

        for (name, saved) in calls {
            let now = config.call_kind(name);
            if now == saved && saved != "undefined" {
                continue;
            }
            return Err(if saved == "builtin" {
                anyhow!(
                    "the saved application{} calls symjit's function `{}`, but the configuration \
                     defines a user function of that name ({})",
                    by,
                    name,
                    now
                )
            } else if now == "undefined" || now == "builtin" {
                anyhow!(
                    "the saved application{} calls the user function `{}` ({}), which the \
                     configuration does not define (Defuns)",
                    by,
                    name,
                    saved
                )
            } else {
                anyhow!(
                    "the saved application{} was compiled for `{}` as a {} function, but the \
                     configuration defines it as a {} function",
                    by,
                    name,
                    saved,
                    now
                )
            });
        }

        Ok(())
    }

    pub fn load(stream: &mut impl Read, config: &Config) -> Result<Self> {
        Self::load_with_version(stream, config, 0)
    }

    /// Reads a saved application (`.sjb`) without compiling it: the program, the saved MIR
    /// (before `Complexifier` for complex models) and the real locations of a complex model.
    /// For code generators outside the crate (see `backend`).
    pub fn read_sjb(
        stream: &mut impl Read,
        config: &Config,
    ) -> Result<(Program, HashSet<Loc>, Mir)> {
        let parts = Self::read_parts(stream, config)?;
        // outside generators (symjit-utils) trust the MIR as symjit's do
        parts.mir.validate(&parts.prog)?;
        Ok((parts.prog, parts.reals, parts.mir))
    }

    /// The version of a saved application (`.sjb`) and the library that wrote it (empty before
    /// version 5), read from the start of the file.
    pub fn sjb_producer(stream: &mut impl Read) -> Result<(usize, String)> {
        let version = Self::read_header(stream)?;
        let producer = if version >= 5 {
            // after the body's length
            let mut bytes = [0u8; 8];
            stream.read_exact(&mut bytes)?;
            super::strings::read(stream)?
        } else {
            String::new()
        };
        Ok((version, producer))
    }

    /// A saved application (`.sjb`) as JSON (mir/json.rs: the "symjit-application" file), without
    /// compiling it: `what` is "json" (with the MIR before complexification) or "json-complex"
    /// (with the MIR of real operations), and the text is the file `dump(path, what)` of the loaded
    /// application writes. A saved complexified MIR (`complexify`, then `save`) has only
    /// "json-complex".
    pub fn sjb_mir_json(stream: &mut impl Read, config: &Config, what: &str) -> Result<String> {
        let SavedParts {
            prog,
            reals,
            mir,
            mask,
            producer,
            calls,
        } = Self::read_parts(stream, config)?;
        let complex = prog.config().is_complex();

        let mir = match what {
            "json" if mir.code.is_complexified => {
                return Err(anyhow!(
                    "a complexified MIR has no MIR before complexification (\"json-complex\" only)"
                ))
            }
            "json" => mir,
            "json-complex" if mir.code.is_complexified => mir,
            // as `with_mir` complexifies the MIR of a loaded application
            "json-complex" if complex => {
                Complexifier::new(&reals, prog.config().clone()).complexify(&mir)?
            }
            "json-complex" => mir,
            _ => {
                return Err(anyhow!(
                    "`what` is \"json\" or \"json-complex\", not {:?} (\"json-wide\" is \
                     made by compiling: `dump` of the loaded application)",
                    what
                ))
            }
        };

        // the file's own producer and call table (computed for a file older than version 5)
        let producer = if producer.is_empty() {
            Self::PRODUCER.to_string()
        } else {
            producer
        };
        let calls = calls.unwrap_or_else(|| Self::call_table(&prog));
        let value = mir::json::application_to_json(&prog, mask, &mir, &reals, &producer, &calls)?;
        Ok(serde_json::to_string(&value)?)
    }

    /// The application as JSON (mir/json.rs: the "symjit-application" file), with the MIR `save`
    /// writes. `from_json` reads it back.
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(&self.save_json()?)?)
    }

    /// The application of a "symjit-application" file (`to_json`, `dump(.., "json")`), compiled as
    /// `load` compiles a saved application; `config` supplies the defined functions. A file with a
    /// complexified MIR cannot be read back (as a saved complexified application cannot).
    pub fn from_json(text: &str, config: &Config) -> Result<Self> {
        let value: serde_json::Value = serde_json::from_str(text)?;
        Self::load_json(&value, config, mir::json::FORMAT_VERSION)
    }

    /// which kernels are prepared as machine code: 1 compiled, 2 fast, 4 simd (as `save` writes it)
    fn prepared_mask(&self) -> usize {
        let machine =
            |c: &Option<MachineCode<f64>>| c.as_ref().is_some_and(|c| c.as_machine().is_some());
        (machine(&self.compiled) as usize)
            | ((machine(&self.compiled_fast) as usize) << 1)
            | ((machine(&self.compiled_simd) as usize) << 2)
    }

    /// the MIR `save` writes: before complexification, unless `complexify` was called; in
    /// compress mode with `promote`, the MIR before the bridge pass (`MirKind::Saved`)
    fn saved_mir(&self) -> Result<Cow<'_, Mir>> {
        if let Some(saved) = self.mirs.get(MirKind::Saved) {
            return self.complexified_if(saved, self.save_complexified);
        }
        Ok(Cow::Borrowed(match self.mirs.get(MirKind::Original) {
            Some(mir) if !self.save_complexified => mir,
            _ => self.mirs.shared(),
        }))
    }

    /// `mir`, a complex application's before complexification, complexified if `complexify`
    fn complexified_if<'a>(&self, mir: &'a Mir, complexify: bool) -> Result<Cow<'a, Mir>> {
        if complexify && self.config.is_complex() {
            Ok(Cow::Owned(
                Complexifier::new(&self.reals, self.config.clone()).complexify(mir)?,
            ))
        } else {
            Ok(Cow::Borrowed(mir))
        }
    }

    /// a loaded application from its parts (a saved application's or a JSON file's): compiled, with
    /// the kernels of `mask` prepared
    fn from_parts(prog: Program, reals: HashSet<Loc>, mir: Mir, mask: usize) -> Result<Self> {
        if mir.code.is_complexified {
            return Err(anyhow!(
                "sjb files with complexified IR cannot be read back."
            ));
        }

        // the code generators trust the MIR: a corrupt or hand-made file is refused here
        mir.validate(&prog)?;

        // the kernels' MIRs, as compiling makes them (`Builder::prepare_kernel_mirs`)
        let mut mir = mir;
        let mut prog = prog;
        let mirs = prog.builder.prepare_kernel_mirs(&mut mir, false)?;

        let mut app = Application::with_mir(prog, reals, mir, mirs)?;

        if mask & 2 != 0 {
            app.prepare_fast();
        }

        if mask & 4 != 0 {
            app.prepare_simd();
        }

        Ok(app)
    }

    // the magic number and the version of a saved application
    fn read_header(stream: &mut impl Read) -> Result<usize> {
        let mut bytes: [u8; 8] = [0; 8];

        stream.read_exact(&mut bytes)?;

        if usize::from_le_bytes(bytes) != Self::MAGIC {
            return Err(anyhow!("invalid magic number (Application)"));
        }

        stream.read_exact(&mut bytes)?;

        let version = usize::from_le_bytes(bytes);

        if version < 3 {
            return Err(anyhow!("invalid sjb version"));
        }

        if version > Self::SJB_VERSION {
            return Err(anyhow!(
                "sjb version {} was written by a newer symjit (this one, {}, reads versions 3 to {})",
                version,
                Self::PRODUCER,
                Self::SJB_VERSION
            ));
        }

        Ok(version)
    }

    // the parts of a saved application: the program, its reals, its MIR, the mask of its
    // prepared kernels, and (version 5) the library that wrote it and its call table
    fn read_parts(stream: &mut impl Read, config: &Config) -> Result<SavedParts> {
        let version = Self::read_header(stream)?;

        if version < 5 {
            return Self::read_body(stream, config, version);
        }

        // version 5: the length of the body, the body, and the checksum of everything before it,
        // checked before the body is parsed
        let body = read_checked_body(stream, version)?;
        let mut rest = &body[..];
        let parts = Self::read_body(&mut rest, config, version)?;
        if !rest.is_empty() {
            return Err(anyhow!(
                "{} bytes after the saved application's calls",
                rest.len()
            ));
        }
        Ok(parts)
    }

    // the parts after the header (version 5: the body, without its length and checksum)
    fn read_body(stream: &mut impl Read, config: &Config, version: usize) -> Result<SavedParts> {
        let mut bytes: [u8; 8] = [0; 8];

        let producer = if version >= 5 {
            super::strings::read(stream)?
        } else {
            String::new()
        };

        let prog = Program::load_with_version(stream, config, version)?;

        stream.read_exact(&mut bytes)?;
        let mask = usize::from_le_bytes(bytes);

        let mir = Mir::load_with_version(stream, prog.config(), version)?;

        let reals = load_reals(stream)?;

        let calls = if version >= 5 {
            stream.read_exact(&mut bytes)?;
            let n = usize::from_le_bytes(bytes);
            // the entries are read one by one: a corrupt count fails at the end of the file
            let mut calls = Vec::new();
            for _ in 0..n {
                let name = super::strings::read(stream)?;
                let kind = super::strings::read(stream)?;
                calls.push((name, kind));
            }
            Some(calls)
        } else {
            None
        };

        Ok(SavedParts {
            prog,
            reals,
            mir,
            mask,
            producer,
            calls,
        })
    }
}

/// FNV-1a (64 bits) of the bytes of `chunks`, in order: the checksum of saved applications
/// (version 5), against corruption (not a cryptographic hash)
pub fn fnv1a64(chunks: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for chunk in chunks {
        for b in chunk.iter() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// the header (magic number, version), the body's length, the body and the checksum of a saved
/// application (version 5)
fn write_checked(stream: &mut impl Write, magic: u64, version: u64, body: &[u8]) -> Result<()> {
    let mut head = Vec::with_capacity(24);
    head.extend_from_slice(&magic.to_le_bytes());
    head.extend_from_slice(&version.to_le_bytes());
    head.extend_from_slice(&(body.len() as u64).to_le_bytes());
    let sum = fnv1a64(&[&head, body]);
    stream.write_all(&head)?;
    stream.write_all(body)?;
    stream.write_all(&sum.to_le_bytes())?;
    Ok(())
}

/// The body of a saved application of version 5, after its header (magic number and version,
/// already read): its length, the body and the checksum, which must match. The body is read in
/// chunks, so that a corrupt length fails at the end of the file instead of allocating it.
fn read_checked_body(stream: &mut impl Read, version: usize) -> Result<Vec<u8>> {
    let mut bytes = [0u8; 8];
    stream.read_exact(&mut bytes)?;
    let len = u64::from_le_bytes(bytes);

    let mut body: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 65536];
    while (body.len() as u64) < len {
        let n = (len - body.len() as u64).min(chunk.len() as u64) as usize;
        stream
            .read_exact(&mut chunk[..n])
            .map_err(|_| anyhow!("the saved application is truncated"))?;
        body.extend_from_slice(&chunk[..n]);
    }

    stream
        .read_exact(&mut bytes)
        .map_err(|_| anyhow!("the saved application is truncated (no checksum)"))?;
    let head: Vec<u8> = [
        (Application::MAGIC as u64).to_le_bytes(),
        (version as u64).to_le_bytes(),
        len.to_le_bytes(),
    ]
    .concat();
    if fnv1a64(&[&head, &body]) != u64::from_le_bytes(bytes) {
        return Err(anyhow!(
            "the saved application is corrupt (its checksum does not match)"
        ));
    }
    Ok(body)
}

fn save_reals(stream: &mut impl Write, reals: &HashSet<Loc>) -> Result<()> {
    let num_elems = reals.len();
    stream.write_all(&num_elems.to_le_bytes())?;

    // sorted, so that the saved bytes do not depend on the iteration order of the HashSet
    let mut codes: Vec<usize> = reals
        .iter()
        .map(|r| match r {
            Loc::Mem(idx) => 0x100000000 | (*idx as usize),
            Loc::Stack(idx) => 0x200000000 | (*idx as usize),
            Loc::Param(idx) => 0x300000000 | (*idx as usize),
        })
        .collect();
    codes.sort_unstable();

    for b in codes {
        stream.write_all(&b.to_le_bytes())?;
    }

    Ok(())
}

fn load_reals(stream: &mut impl Read) -> Result<HashSet<Loc>> {
    let mut bytes: [u8; 8] = [0; 8];

    stream.read_exact(&mut bytes)?;
    let num_elems = usize::from_le_bytes(bytes);

    let mut reals: HashSet<Loc> = HashSet::new();

    for _ in 0..num_elems {
        stream.read_exact(&mut bytes)?;
        let b = usize::from_le_bytes(bytes);

        let r = match b >> 32 {
            1 => Loc::Mem((b & 0xffffffff) as u32),
            2 => Loc::Stack((b & 0xffffffff) as u32),
            3 => Loc::Param((b & 0xffffffff) as u32),
            _ => return Err(anyhow!("invalid loc")),
        };
        reals.insert(r);
    }

    Ok(reals)
}

impl Storage for Application {
    /// Writes the saved application (`.sjb` version 5, or 6: `SJB_VERSION`): the magic number, the version, the
    /// length of the body, the body (the producer, the program, the prepared kernels, the MIR,
    /// the reals and the calls) and an FNV-1a checksum of everything before it.
    fn save(&self, stream: &mut impl Write) -> Result<()> {
        let mut body: Vec<u8> = Vec::new();
        super::strings::write(&mut body, Self::PRODUCER)?;

        self.prog.save(&mut body)?;
        body.write_all(&self.prepared_mask().to_le_bytes())?;
        let mir = self.saved_mir()?;
        let version = if mir.needs_new_format() {
            Self::SJB_VERSION
        } else {
            Self::SJB_VERSION_BASE
        };
        mir.save(&mut body)?;
        save_reals(&mut body, &self.reals)?;

        let calls = Self::call_table(&self.prog);
        body.write_all(&calls.len().to_le_bytes())?;
        for (name, kind) in &calls {
            super::strings::write(&mut body, name)?;
            super::strings::write(&mut body, kind)?;
        }

        write_checked(stream, Self::MAGIC as u64, version as u64, &body)
    }

    fn load_with_version(stream: &mut impl Read, config: &Config, _version: usize) -> Result<Self> {
        let parts = Self::read_parts(stream, config)?;
        Self::check_calls(&parts.prog, parts.calls.as_deref(), &parts.producer)?;
        Self::from_parts(parts.prog, parts.reals, parts.mir, parts.mask)
    }

    /// what `save` writes, as JSON (mir/json.rs): the "symjit-application" file
    fn save_json(&self) -> Result<serde_json::Value> {
        mir::json::application_to_json(
            &self.prog,
            self.prepared_mask(),
            &*self.saved_mir()?,
            &self.reals,
            Self::PRODUCER,
            &Self::call_table(&self.prog),
        )
    }

    /// the application of a "symjit-application" file, compiled as `load` compiles a saved one;
    /// `version` is unused (the file says its own)
    fn load_json(value: &serde_json::Value, config: &Config, _version: usize) -> Result<Self> {
        let parts = mir::json::application_from_json(value, config)?;
        Self::check_calls(&parts.prog, parts.calls.as_deref(), &parts.producer)?;
        Self::from_parts(parts.prog, parts.reals, parts.mir, parts.mask)
    }
}

/// The parts of a saved application (`.sjb` or "symjit-application" JSON): its program, the reals
/// of a complex model, its MIR, the mask of its prepared kernels (1 compiled, 2 fast, 4 simd), the
/// library that wrote it (empty before sjb version 5 and JSON format 2) and the kinds of the
/// functions it calls (None before them).
pub(crate) struct SavedParts {
    pub prog: Program,
    pub reals: HashSet<Loc>,
    pub mir: Mir,
    pub mask: usize,
    pub producer: String,
    pub calls: Option<Vec<(String, String)>>,
}
