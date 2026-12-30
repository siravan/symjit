use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::io::{Read, Write};

use crate::bridge::Pool;

use super::allocator::GreedyAllocator;
use super::block::Block;
use super::compactor::Compactor;
use super::config::{Config, Generated};
use super::generator::Generator;
use super::mir::json::{const_bits, parse_bits};
use super::mir::{Mir, MirKind, MirLibrary};
use super::node::Node;
use super::operation::Operation;
use super::symbol::SymbolTable;
use super::utils::Storage;

#[derive(Debug, Clone)]
pub struct Builder {
    pub primary_block: Block,
    pub consts: Vec<f64>,
    pub ft: HashSet<String>, // function table (the name of functions),
    pub count_loops: usize,
    pub config: Config,
    /// The stack of the MIR `save` writes (`prepare_kernel_mirs`; read from a saved file), and of
    /// every MIR without its own (`Mir::count_stack`); `None`: the symbols' (`stack_size`).
    pub count_stack: Option<usize>,
    pub salt: Option<String>,
}

impl Default for Builder {
    fn default() -> Self {
        // not `Config::default()`, which reads `symjit.toml`
        let config = Config::builtin();

        Builder {
            primary_block: Block::new(config.clone()),
            consts: Vec::new(),
            ft: HashSet::new(),
            count_loops: 0,
            config,
            count_stack: None,
            salt: None,
        }
    }
}

impl Builder {
    const MAGIC: usize = 0x12f21e25abe627bc;

    pub fn new(config: Config) -> Builder {
        Builder {
            primary_block: Block::new(config.clone()),
            consts: Vec::new(),
            ft: HashSet::new(),
            count_loops: 0,
            config,
            count_stack: None,
            salt: None,
        }
    }

    pub fn set_salt(&mut self, salt: String) {
        self.salt = Some(salt);
    }

    pub fn symbol_table(&mut self) -> &mut SymbolTable {
        &mut self.block().sym_table
    }

    pub fn stack_size(&self) -> usize {
        match self.count_stack {
            Some(size) => size,
            None => self.primary_block.sym_table.num_stack,
        }
    }

    /// the stack of `mir`: its own (`Mir::count_stack`), or the program's
    pub fn stack_of(&self, mir: &Mir) -> usize {
        mir.count_stack.unwrap_or_else(|| self.stack_size())
    }

    pub fn block(&mut self) -> &mut Block {
        &mut self.primary_block
    }

    pub fn block_shared(&self) -> &Block {
        &self.primary_block
    }

    pub fn has_loop(&self) -> bool {
        self.count_loops > 0
    }

    pub fn add_assign(&mut self, lhs: Node, rhs: Node) -> Result<Node> {
        self.block().add_assign(lhs.clone(), rhs);
        Ok(lhs)
    }

    pub fn add_unary(&mut self, op: Operation, arg: Node) -> Result<Node> {
        // a user function of the same name is called instead (it shadows the built-in one)
        if op.as_str() == "sign" && self.config.user_func("sign").is_none() {
            return self.create_sign(arg);
        }

        if !self.config.is_intrinsic_unary(&op) {
            self.ft.insert(op.to_string());
        }

        self.create_unary(op, arg)
    }

    pub fn add_binary(&mut self, op: Operation, left: Node, right: Node) -> Result<Node> {
        if op.as_str() == "power" && self.config.user_func("power").is_none() {
            if let Some(val) = right.as_int_const() {
                if let Some(left) = left.as_const() {
                    return self.create_const(left.powi(val));
                }

                match val {
                    0 => return self.create_const(1.0),
                    1 => return Ok(left),
                    2 => return self.create_unary(Operation::new("square"), left),
                    3 => return self.create_unary(Operation::new("cube"), left),
                    -1 => return self.create_unary(Operation::new("recip"), left),
                    // invert first: x^n may overflow (or underflow) while x^-n is representable
                    -2 | -3 if self.config.stable_math() => {
                        let arg = self.create_unary(Operation::new("recip"), left)?;
                        let op = if val == -2 { "square" } else { "cube" };
                        return self.create_unary(Operation::new(op), arg);
                    }
                    -2 => {
                        let arg = self.create_unary(Operation::new("square"), left)?;
                        return self.create_unary(Operation::new("recip"), arg);
                    }
                    -3 => {
                        let arg = self.create_unary(Operation::new("cube"), left)?;
                        return self.create_unary(Operation::new("recip"), arg);
                    }
                    _ => {
                        return self.create_powi(left, val);
                    }
                }
            };

            if let Some(val) = right.as_const() {
                const ONE_THIRD: f64 = 1.0 / 3.0;

                match val {
                    0.5 => return self.create_unary(Operation::new("root"), left),
                    ONE_THIRD if self.config.user_func("cbrt").is_none() => {
                        return self.add_unary(Operation::new("cbrt"), left)
                    }
                    1.5 => {
                        let arg = self.create_unary(Operation::new("root"), left.clone())?;
                        return self.create_binary(Operation::Times, left, arg);
                    }
                    _ => {}
                }
            }
        }

        if !self.config.is_intrinsic_binary(&op) {
            self.ft.insert(op.to_string());
        }

        self.create_binary(op, left, right)
    }

    pub fn add_loop_prefix(
        &mut self,
        op: Operation,
        var: Node,
        start: Node,
    ) -> Result<(Node, usize)> {
        assert!(op.as_str() == "Sum" || op.as_str() == "Product");

        let accum_var = self.block().create_tmp();

        self.block().add_assign(var, start);
        let init = self.create_const(if op.as_str() == "Sum" { 0.0 } else { 1.0 })?;
        self.block().add_assign(accum_var.clone(), init);

        let label = format!(".L{}", self.count_loops);
        self.count_loops += 1;
        self.block().add_label(&label);

        Ok((accum_var, self.count_loops - 1))
    }

    pub fn add_loop_body(
        &mut self,
        op: Operation,
        eq: Node,
        var: Node,
        end: Node,
        accum_var: Node,
        loop_id: usize,
    ) -> Result<Node> {
        let p = if op.as_str() == "Sum" {
            self.create_binary(Operation::Plus, accum_var.clone(), eq)?
        } else {
            self.create_binary(Operation::Times, accum_var.clone(), eq)?
        };

        self.add_assign(accum_var.clone(), p)?;
        let one = self.create_const(1.0)?;
        let q = self.create_binary(Operation::Plus, var.clone(), one.clone())?;
        self.add_assign(var.clone(), q)?;
        let cond = self.create_binary(Operation::new("leq"), var, end)?;
        let label = format!(".L{}", loop_id);
        self.block().add_branch_if(cond, &label, true);

        Ok(accum_var)
    }

    /// sympy's `sign`: 1, -1, or |x| (0 for +-0, NaN for NaN, as numpy) for a real x; z / |z|
    /// (0 at 0) for a complex z. The comparisons are `lt` (NaN gives false; `gt` would give true).
    pub fn create_sign(&mut self, arg: Node) -> Result<Node> {
        let zero = self.create_const(0.0)?;
        let arg = self.block().share(arg);

        if self.config.is_complex() {
            let abs = self.create_unary(Operation::new("abs"), arg.clone())?;
            let abs = self.block().share(abs);
            let cond = self.create_binary(Operation::new("eq"), abs.clone(), zero)?;
            let unit = self.create_binary(Operation::Divide, arg.clone(), abs)?;
            return self.create_ifelse(cond, arg, unit);
        }

        let one = self.create_const(1.0)?;
        let minus_one = self.create_const(-1.0)?;
        let neg = self.create_binary(Operation::new("lt"), arg.clone(), zero.clone())?;
        let abs = self.create_unary(Operation::new("abs"), arg.clone())?;
        let x0 = self.create_ifelse(neg, minus_one, abs)?;
        let pos = self.create_binary(Operation::new("lt"), zero, arg)?;
        self.create_ifelse(pos, one, x0)
    }

    pub fn create_ifelse(&mut self, cond: Node, true_val: Node, false_val: Node) -> Result<Node> {
        Ok(self.block().create_ifelse(cond, true_val, false_val))
    }

    pub fn create_void(&mut self) -> Result<Node> {
        Ok(self.block().create_void())
    }

    pub fn create_const(&mut self, val: f64) -> Result<Node> {
        for (idx, v) in self.consts.iter().enumerate() {
            if *v == val {
                return Ok(Node::Const {
                    val,
                    idx: idx as u32,
                });
            }
        }

        self.consts.push(val);

        let n = self.consts.len();
        Ok(self.block().create_const(val, (n - 1) as u32))
    }

    pub fn create_var(&mut self, name: &str) -> Result<Node> {
        let sym = self
            .symbol_table()
            .find_sym(name)
            .ok_or_else(|| anyhow!("variable {} not found", name))?;

        Ok(self.block().create_var(sym))
    }

    pub fn load_args(&mut self, args: Vec<Node>) -> Result<()> {
        self.block().load_args(args);
        Ok(())
    }

    pub fn create_unary(&mut self, op: Operation, arg: Node) -> Result<Node> {
        Ok(self.block().create_unary(op, arg))
    }

    pub fn create_powi(&mut self, arg: Node, power: i32) -> Result<Node> {
        Ok(self.block().create_powi(arg, power))
    }

    pub fn create_modular_powi(&mut self, left: Node, right: Node, power: i32) -> Result<Node> {
        Ok(self.block().create_modular_powi(left, right, power))
    }

    pub fn create_binary(&mut self, op: Operation, left: Node, right: Node) -> Result<Node> {
        let node = match &op {
            Operation::Times if left.is_const(-1.0) => {
                self.create_unary(Operation::new("neg"), right)?
            }
            Operation::Times if right.is_const(-1.0) => {
                self.create_unary(Operation::new("neg"), left)?
            }
            Operation::Times if left.is_const(1.0) && !right.is_leaf_const() => right,
            Operation::Times if left.is_const(1.0) && right.is_leaf_const() => {
                self.create_unary(Operation::new("real"), right)?
            }
            Operation::Times if right.is_const(1.0) && !left.is_leaf_const() => left,
            Operation::Times if right.is_const(1.0) && left.is_leaf_const() => {
                self.create_unary(Operation::new("real"), left)?
            }
            Operation::Times if left.is_unary("recip") => {
                self.create_binary(Operation::Divide, right, left.arg().unwrap())?
            }
            Operation::Times if right.is_unary("recip") => {
                self.create_binary(Operation::Divide, left, right.arg().unwrap())?
            }
            Operation::Times
                if right.is_unary("conjugate") && right.hashof_arg().unwrap() == left.hashof() =>
            {
                self.create_unary(Operation::new("abs2"), left)?
            }
            Operation::Times
                if left.is_unary("conjugate") && left.hashof_arg().unwrap() == right.hashof() =>
            {
                self.create_unary(Operation::new("abs2"), right)?
            }
            // `x * i` and `x * -i` (complex kernels; a real kernel multiplies by the real part, 0)
            Operation::Times if right.is_imaginary_unit() && self.config.is_complex() => {
                self.create_unary(Operation::new("times_i"), left)?
            }
            Operation::Times if left.is_imaginary_unit() && self.config.is_complex() => {
                self.create_unary(Operation::new("times_i"), right)?
            }
            Operation::Times if right.is_neg_imaginary_unit() && self.config.is_complex() => {
                self.create_unary(Operation::new("times_neg_i"), left)?
            }
            Operation::Times if left.is_neg_imaginary_unit() && self.config.is_complex() => {
                self.create_unary(Operation::new("times_neg_i"), right)?
            }
            Operation::Divide if right.is_unary("recip") => {
                self.create_binary(Operation::Times, left, right.arg().unwrap())?
            }
            Operation::Plus if left.is_unary("neg") => {
                self.create_binary(Operation::Minus, right, left.arg().unwrap())?
            }
            Operation::Plus if right.is_unary("neg") => {
                self.create_binary(Operation::Minus, left, right.arg().unwrap())?
            }
            Operation::Op(s) => match s.as_str() {
                "rem" if left.is_unary("_powi_") && !self.config.is_complex() => {
                    let (arg, power) = left.arg_power().unwrap();
                    self.create_modular_powi(arg, right, power)?
                }
                "heaviside" => {
                    /*
                     * In sympy, Heaviside is considered a binary operator,
                     * where the second argument is the value at 0 (defaults to 0.5).
                     */
                    let zero = self.create_const(0.0)?;
                    let one = self.create_const(1.0)?;

                    let x = self.block().share(left); // read twice

                    // x == 0 ? right : (0 <= x) & 1.0; `leq`, not `geq`: false for a NaN on every
                    // target
                    let c = self.create_binary(Operation::new("eq"), x.clone(), zero.clone())?;
                    let pos = self.create_binary(Operation::new("leq"), zero, x)?;
                    let step = self.create_binary(Operation::new("and"), pos, one)?;
                    self.create_ifelse(c, right, step)?
                }
                // note: block() is needed here to prevent a infinite loop
                _ => self.block().create_binary(op, left, right),
            },
            _ => self.block().create_binary(op, left, right),
        };

        Ok(node)
    }

    pub fn compile_mir(&mut self, mir: &mut Mir) -> Result<()> {
        self.block().eliminate();
        self.block().trim_statements();

        #[cfg(feature = "async")]
        {
            let every = self.config.yield_every();
            if every > 0 && !self.config.compress() {
                let zero = self.create_const(0.0)?;
                let count = self.block().insert_yields(every, zero);
                if count > 0 {
                    self.ft.insert("_yield_".to_string());
                }
            }
        }

        let salt = self.salt.clone();
        self.block().compile(mir, salt)?;
        self.block().compile_subroutines(mir)
    }

    /// The optimizations of `mir`, the shared MIR, and the kernels' MIRs
    /// (`prepare_kernel_mirs`): the library `Application::with_mir` takes, with `mir`.
    pub fn optimize_mir(&mut self, mir: &mut Mir) -> Result<MirLibrary> {
        let opt_level = self.config.opt_level();

        if opt_level >= 1
        /*&& !self.config.compress()*/
        {
            mir.optimize_peephole(1);

            /*
                combining sin and cos into sin_cos
                currently inactive because it is in fact slower!
            */
            mir.optimize_peephole(2);
        }

        if opt_level >= 2 {
            GreedyAllocator::new(self.config.clone(), self.config.count_scratch() as usize)
                .optimize(mir)?;
        }

        let mirs = self.prepare_kernel_mirs(mir, true)?;
        mir.add_consts(&self.consts);
        mir.populate_labels();
        Ok(mirs)
    }

    /// The MIRs the kernels are compiled from, made alike when compiling (`optimize_mir`, after
    /// the greedy allocator) and when loading (`Application::from_parts`, from the saved MIR):
    ///
    ///   - `promote`: `mir`, the MIR every kernel shares and the one saved, gets the portable
    ///     registers (`Pool::Portable`; on loaded MIR, which went through it already, it finds
    ///     little or nothing more to do: it is there for MIR assembled outside symjit). In
    ///     compress mode the MIR saved is a copy from before it (`MirKind::Saved`): the pass
    ///     lowers the funclets' `SaveArgs` with this target's register arguments (`Reg::Raw`,
    ///     `Config::register_args`), and a loaded application lowers them for its own;
    ///   - `compact` (`fresh`, or in compress mode with `promote`: a loaded MIR was compacted
    ///     before it was saved, unless it is `saved`): its stack slots are reused;
    ///   - the kernels with more registers get their own copies of that MIR (`MirKind::Wide`,
    ///     `MirKind::FastComplex`), allocated for their pools;
    ///   - `inline_math`: the kernels that compute the math functions get copies of the finished
    ///     MIRs with funclets for them (`MirKind::MathSimd`, `MathShared`, `MathWide`).
    ///
    /// Each MIR gets its stack (`Mir::count_stack`), and `count_stack` becomes the stack of the
    /// MIR `save` writes. The copies start from the shared MIR, as the only MIR a loaded
    /// application has, so that a loaded application compiles the kernels it had
    /// (`tests/kernel_mirs.rs`). Returns the copies: the library `Application::with_mir` takes.
    pub fn prepare_kernel_mirs(&mut self, mir: &mut Mir, fresh: bool) -> Result<MirLibrary> {
        let mut mirs = MirLibrary::new();
        let mut stack = self.stack_of(mir);

        // compress mode: the MIR saved is the one before the bridge, not compacted
        let lowers = self.config.promote() && self.config.compress();
        if lowers {
            let mut saved = mir.clone();
            saved.count_stack = Some(stack);
            saved.add_consts(&self.consts);
            saved.populate_labels();
            mirs.insert(MirKind::Saved, saved);
        }
        let saved_stack = stack;

        if self.config.promote() {
            stack = stack.max(crate::dag::allocate(
                &self.config,
                Pool::Portable,
                mir,
                fresh,
            )?);
        }

        if (fresh || lowers) && self.config.compact() {
            stack = Compactor::new(self.config.clone()).compact(mir)?;
        }

        mir.count_stack = Some(stack);
        self.count_stack = Some(if lowers { saved_stack } else { stack });

        if self.config.wants_wide_mir() {
            mirs.insert(MirKind::Wide, self.kernel_mir(mir, Pool::Wide)?);
        }

        if self.config.wants_fast_complex_mir() {
            mirs.insert(
                MirKind::FastComplex,
                self.kernel_mir(mir, Pool::FastComplex)?,
            );
        }

        Ok(mirs)
    }

    /// `inline_math`: adds the MIRs with the math functions as funclets (`crate::libm::inline`),
    /// copies of finished MIRs, so that the others (and `save`, `dump`) do not change. None for a
    /// program without such calls. `mir` is the shared one; a complex program's MIRs are complexified
    /// first (`Application::with_mir`).
    pub fn inline_math(&self, mir: &Mir, mirs: &mut MirLibrary) -> Result<()> {
        let config = &self.config;
        if !config.inline_math() {
            return Ok(());
        }
        let mut shared = mir.clone();
        shared.add_consts(&self.consts);

        if config.inline_math_all() {
            if let Some(m) = crate::libm::inline(&shared, config, Pool::Portable)? {
                mirs.insert(MirKind::MathShared, m);
            }
            if config.uses_wide_mir(Generated::Scalar)
                && let Some(wide) = mirs.get(MirKind::Wide)
                && let Some(m) = crate::libm::inline(wide, config, Pool::Wide)?
            {
                mirs.insert(MirKind::MathWide, m);
            }
        }

        if config.use_simd() {
            // the MIR the SIMD kernel takes, and its registers: the AVX2 kernel, which has the
            // portable ones, also stands in for an AVX-512 kernel over the stack limit
            let wide = mirs.get(MirKind::Wide);
            let fits = |m: &Mir| {
                let bytes = self.stack_of(m) * config.max_lanes() * std::mem::size_of::<f64>();
                config.is_arm64() || (config.use_simd512() && bytes <= config.stack_limit())
            };
            let (base, pool) = match wide {
                Some(wide) if fits(wide) => (wide, Pool::Wide),
                _ if fits(&shared) => (&shared, Pool::Wide),
                _ => (&shared, Pool::Portable),
            };
            if let Some(m) = crate::libm::inline(base, config, pool)? {
                mirs.insert(MirKind::MathSimd, m);
            }
        }
        Ok(())
    }

    /// A kernel's own MIR: a copy of the shared `mir` with the registers of `pool`
    /// (`crate::dag::allocate`: the bridge or the `dag` allocator), with its stack
    fn kernel_mir(&self, mir: &Mir, pool: Pool) -> Result<Mir> {
        let mut m = mir.clone();
        let need = crate::dag::allocate(&self.config, pool, &mut m, false)?;
        let stack = self.stack_of(mir).max(need);
        m.count_stack = Some(if self.config.compact() {
            Compactor::new(self.config.clone()).compact(&mut m)?
        } else {
            stack
        });
        m.add_consts(&self.consts);
        m.populate_labels();
        Ok(m)
    }

    fn save_registers(mir: &Mir, ir: &mut impl Generator) {
        let used = mir.used_registers();
        ir.save_used_registers(&used);
    }

    fn restore_registers(mir: &Mir, ir: &mut impl Generator) {
        let used = mir.used_registers();
        ir.load_used_registers(&used);
    }

    pub fn compile_from_mir(
        &mut self,
        mir: &Mir,
        ir: &mut impl Generator,
        count_states: usize,
        count_obs: usize,
        count_params: usize,
    ) -> Result<()> {
        let cap = self.stack_of(mir);
        ir.set_count_consts(self.consts_of(mir).len());
        ir.prologue_indirect(cap, count_states, count_obs, count_params);

        Self::save_registers(mir, ir);
        ir.mark("@body");
        mir.rerun(ir)?;
        ir.mark("@body_end");
        Self::restore_registers(mir, ir);

        ir.epilogue_indirect(cap, count_states, count_obs, count_params);
        ir.align();
        ir.mark_data();
        self.append_const_section(mir, ir);
        self.append_vt_section(mir, ir);
        ir.seal();

        Ok(())
    }

    pub fn compile_fast_from_mir(
        &mut self,
        mir: &Mir,
        ir: &mut impl Generator,
        count_states: usize,
        count_obs: usize,
        idx_ret: i32,
    ) -> Result<()> {
        self.block().eliminate();
        let cap = self.stack_of(mir);
        ir.set_count_consts(self.consts_of(mir).len());
        ir.prologue_fast(cap, count_states, count_obs);

        Self::save_registers(mir, ir);
        ir.mark("@body");
        mir.rerun(ir)?;
        ir.mark("@body_end");
        Self::restore_registers(mir, ir);

        ir.epilogue_fast(cap, count_states, count_obs, idx_ret);
        ir.align();
        ir.mark_data();
        self.append_const_section(mir, ir);
        self.append_vt_section(mir, ir);
        ir.seal();

        Ok(())
    }

    /// The constants of a kernel compiled from `mir`: the program's, or the MIR's own, which are
    /// the program's and more (the inlined math functions')
    fn consts_of<'a>(&'a self, mir: &'a Mir) -> &'a [f64] {
        if mir.consts.len() > self.consts.len() {
            &mir.consts
        } else {
            &self.consts
        }
    }

    fn append_const_section(&self, mir: &Mir, ir: &mut impl Generator) {
        ir.add_consts(self.consts_of(mir));
    }

    fn append_vt_section(&self, mir: &Mir, ir: &mut impl Generator) {
        for op in self.ft.iter() {
            let p = mir.find_op(op).expect("func not found");
            ir.add_func(op, p);
        }

        /*
        if !self.config.is_complex() {
            let p = mir.find_op("sin_cos").expect("func not found");
            ir.add_func("sin_cos", p);
        }
        */
    }
}

impl Storage for Builder {
    fn save(&self, stream: &mut impl Write) -> Result<()> {
        stream.write_all(&Self::MAGIC.to_le_bytes())?;
        stream.write_all(&self.count_loops.to_le_bytes())?;

        // the stack of the MIR saved (`count_stack`)
        stream.write_all(&self.stack_size().to_le_bytes())?;

        stream.write_all(&self.consts.len().to_le_bytes())?;

        for x in self.consts.iter() {
            stream.write_all(&x.to_le_bytes())?;
        }

        stream.write_all(&self.ft.len().to_le_bytes())?;

        // sorted, so that the saved bytes do not depend on the iteration order of the HashSet
        let mut ft: Vec<&String> = self.ft.iter().collect();
        ft.sort();

        for s in ft {
            super::strings::write(stream, s)?;
        }

        Ok(())
    }

    fn load_with_version(stream: &mut impl Read, config: &Config, _version: usize) -> Result<Self> {
        let mut bytes: [u8; 8] = [0; 8];

        stream.read_exact(&mut bytes)?;

        if usize::from_le_bytes(bytes) != Self::MAGIC {
            return Err(anyhow!("invalid magic number (Program)"));
        }

        let mut builder = Builder::new(config.clone());

        stream.read_exact(&mut bytes)?;
        builder.count_loops = usize::from_le_bytes(bytes);

        stream.read_exact(&mut bytes)?;
        builder.count_stack = Some(usize::from_le_bytes(bytes));

        stream.read_exact(&mut bytes)?;
        let num_consts = usize::from_le_bytes(bytes);

        for _ in 0..num_consts {
            stream.read_exact(&mut bytes)?;
            builder.consts.push(f64::from_le_bytes(bytes));
        }

        stream.read_exact(&mut bytes)?;
        let num_ft = usize::from_le_bytes(bytes);

        for _ in 0..num_ft {
            builder.ft.insert(super::strings::read(stream)?);
        }

        Ok(builder)
    }

    /// what `save` writes: the loop count, the stack size, the constants (bit patterns) and the
    /// function table (sorted)
    fn save_json(&self) -> Result<serde_json::Value> {
        let mut ft: Vec<String> = self.ft.iter().cloned().collect();
        ft.sort();

        Ok(serde_json::to_value(JsonBuilder {
            count_loops: self.count_loops,
            count_stack: self.stack_size(),
            consts: self.consts.iter().map(|x| const_bits(*x)).collect(),
            ft,
        })?)
    }

    fn load_json(value: &serde_json::Value, config: &Config, _version: usize) -> Result<Self> {
        let j: JsonBuilder = serde_json::from_value(value.clone())?;
        let mut builder = Builder::new(config.clone());
        builder.count_loops = j.count_loops;
        builder.count_stack = Some(j.count_stack);
        builder.consts = j
            .consts
            .iter()
            .map(|s| parse_bits(s))
            .collect::<Result<_>>()?;
        builder.ft = j.ft.into_iter().collect();
        Ok(builder)
    }
}

/// a builder's JSON form (`Storage::save_json`)
#[derive(Serialize, Deserialize)]
struct JsonBuilder {
    count_loops: usize,
    count_stack: usize,
    consts: Vec<String>,
    ft: Vec<String>,
}
