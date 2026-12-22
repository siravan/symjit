use anyhow::{anyhow, Result};

use std::cell::RefCell;
use std::collections::HashSet;
use std::fmt;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::rc::Rc;

use super::mir::Mir;
use super::operation::Operation;
use super::symbol::{Loc, Symbol};
use super::utils::reg;

const COMMUTATIVE: &[&str] = &["plus", "times", "eq", "neq", "and", "or", "xor"];

#[derive(Clone)]
pub enum Node {
    Void,
    Const {
        val: f64,
        idx: u32,
    },
    Var {
        sym: Rc<RefCell<Symbol>>,
    },
    Unary {
        op: Operation,
        arg: Box<Node>,
        power: i32,
        ershov: u8,
        h: u64,
        w: u32,
    },
    Binary {
        op: Operation,
        left: Box<Node>,
        right: Box<Node>,
        power: i32,
        ershov: u8,
        h: u64,
        w: u32,
    },
    /// `cond ? left : right`, all three evaluated; `cond` is a comparison's mask
    Ternary {
        cond: Box<Node>,
        left: Box<Node>,
        right: Box<Node>,
        ershov: u8,
        h: u64,
        w: u32,
    },
}

impl Node {
    pub fn hashof(&self) -> u64 {
        let mut hasher = DefaultHasher::new();

        match self {
            Node::Void => b"void".hash(&mut hasher),
            Node::Const { idx, .. } => {
                b"const".hash(&mut hasher);
                idx.hash(&mut hasher);
            }
            Node::Var { sym, .. } => {
                b"var".hash(&mut hasher);
                sym.borrow().hash(&mut hasher);
            }
            Node::Unary { h, .. } => {
                return *h;
            }
            Node::Binary { h, .. } | Node::Ternary { h, .. } => {
                return *h;
            }
        };

        hasher.finish()
    }

    pub fn weightof(&self) -> u32 {
        match self {
            Node::Void => 0,
            Node::Const { .. } | Node::Var { .. } => 1,
            Node::Unary { w, .. } => *w,
            Node::Binary { w, .. } | Node::Ternary { w, .. } => *w,
        }
    }

    pub fn create_void() -> Node {
        Node::Void
    }

    pub fn create_const(val: f64, idx: u32) -> Node {
        Node::Const { val, idx }
    }

    pub fn create_var(sym: Rc<RefCell<Symbol>>) -> Node {
        Node::Var { sym }
    }

    pub fn create_unary(op: Operation, arg: Node, power: i32) -> Node {
        let e = arg.ershov_number();

        let mut hasher = DefaultHasher::new();
        op.hash(&mut hasher);
        arg.hashof().hash(&mut hasher);
        power.hash(&mut hasher);

        let w = 1 + arg.weightof();

        Node::Unary {
            op,
            arg: Box::new(arg),
            ershov: e,
            power,
            h: hasher.finish(),
            w,
        }
    }

    /// The hash of a call `op(left, right)`: a call is not commutative, so the arguments are
    /// hashed in order (as `create_binary` does for an operation not in `COMMUTATIVE`). The
    /// call cache of `Block::break_call_binary` is keyed by it.
    pub fn hash_call(op: &Operation, left: &Node, right: &Node) -> u64 {
        let mut hasher = DefaultHasher::new();
        b"call".hash(&mut hasher);
        op.hash(&mut hasher);
        left.hashof().hash(&mut hasher);
        right.hashof().hash(&mut hasher);
        hasher.finish()
    }

    pub fn create_binary(op: Operation, left: Node, right: Node, power: i32) -> Node {
        let e = Self::calc_ershov(&left, &right);

        let mut hasher = DefaultHasher::new();
        op.hash(&mut hasher);
        power.hash(&mut hasher);

        let mut l = left.hashof();
        let mut r = right.hashof();

        (l, r) = if COMMUTATIVE.contains(&op.as_str()) && l > r {
            (r, l)
        } else {
            (l, r)
        };

        l.hash(&mut hasher);
        r.hash(&mut hasher);

        let w = 1 + left.weightof() + right.weightof();

        Node::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
            ershov: e,
            power,
            h: hasher.finish(),
            w,
        }
    }

    /// The select `cond ? left : right`
    pub fn create_ifelse(cond: Node, left: Node, right: Node) -> Node {
        let mut hasher = DefaultHasher::new();
        b"ifelse".hash(&mut hasher);
        cond.hashof().hash(&mut hasher);
        left.hashof().hash(&mut hasher);
        right.hashof().hash(&mut hasher);

        let ershov = Self::calc_ershov_ternary([&cond, &left, &right]);
        let w = 1 + cond.weightof() + left.weightof() + right.weightof();

        Node::Ternary {
            cond: Box::new(cond),
            left: Box::new(left),
            right: Box::new(right),
            ershov,
            h: hasher.finish(),
            w,
        }
    }

    pub fn create_powi(arg: Node, power: i32) -> Node {
        Self::create_unary(Operation::new("_powi_"), arg, power)
    }

    pub fn create_modular_powi(left: Node, right: Node, power: i32) -> Node {
        Self::create_binary(Operation::new("_powi_mod_"), left, right, power)
    }

    pub fn first(&mut self) -> Option<&mut Node> {
        match self {
            Node::Unary { arg, .. } => Some(arg),
            Node::Binary { left, right, .. } => {
                let el = left.ershov_number();
                let er = right.ershov_number();
                if el >= er {
                    Some(left)
                } else {
                    Some(right)
                }
            }
            _ => None,
        }
    }

    pub fn second(&mut self) -> Option<&mut Node> {
        match self {
            Node::Unary { .. } => None,
            Node::Binary { left, right, .. } => {
                let el = left.ershov_number();
                let er = right.ershov_number();
                if el >= er {
                    Some(right)
                } else {
                    Some(left)
                }
            }
            _ => None,
        }
    }

    /// Ershov number is the number of temporary registers needed to
    /// compile a given node
    pub fn ershov_number(&self) -> u8 {
        match self {
            Node::Void => 0,
            Node::Const { .. } | Node::Var { .. } => 1,
            Node::Unary { ershov, .. }
            | Node::Binary { ershov, .. }
            | Node::Ternary { ershov, .. } => *ershov,
        }
    }

    pub fn calc_ershov(left: &Node, right: &Node) -> u8 {
        let l = left.ershov_number();
        let r = right.ershov_number();

        if l == r {
            l + 1
        } else {
            l.max(r)
        }
    }

    /// The order the children of a ternary node are evaluated in (indices into `c`): decreasing
    /// Ershov numbers, ties in the order given
    pub fn ternary_order(c: [&Node; 3]) -> [usize; 3] {
        let mut order = [0, 1, 2];
        order.sort_by_key(|&i| std::cmp::Reverse(c[i].ershov_number()));
        order
    }

    /// The k-th child evaluated (`ternary_order`) finds the k results before it in registers:
    /// max(e1, e2 + 1, e3 + 2) for e1 >= e2 >= e3
    pub fn calc_ershov_ternary(c: [&Node; 3]) -> u8 {
        let [a, b, d] = Self::ternary_order(c).map(|i| c[i].ershov_number());
        a.max(b + 1).max(d + 2)
    }

    pub fn topology(&self) -> String {
        match self {
            Self::Void => "?".into(),
            Self::Var { .. } => "X".into(),
            Self::Const { idx, .. } => format!("C[{}]", idx),
            Self::Unary { op, arg, power, .. } => {
                if *power == 1 {
                    format!("{}U[{}]", arg.topology(), op.as_str())
                } else {
                    format!("{}U[{}^{}]", arg.topology(), op.as_str(), power)
                }
            }
            Self::Binary {
                op,
                left,
                right,
                power,
                ..
            } => {
                let l = left.topology();
                let r = right.topology();

                match op {
                    Operation::Plus => format!("{}{}+", l, r),
                    Operation::Minus => format!("{}{}-", l, r),
                    Operation::Times => format!("{}{}*", l, r),
                    Operation::Divide => format!("{}{}/", l, r),
                    op => {
                        if *power == 1 {
                            format!("{}{}B[{}]", l, r, op.as_str())
                        } else {
                            format!("{}{}B[{}^{}]", l, r, op.as_str(), power)
                        }
                    }
                }
            }
            Self::Ternary {
                cond, left, right, ..
            } => format!(
                "{}{}{}T[ifelse]",
                cond.topology(),
                left.topology(),
                right.topology()
            ),
        }
    }

    /// The main entry point to compile an expression tree
    /// should be called on the root of the expression tree
    pub fn compile_tree(&self, mir: &mut Mir) -> Result<u8> {
        self.compile(mir, 0)
    }

    pub fn compile(&self, mir: &mut Mir, base: u8) -> Result<u8> {
        match self {
            Node::Void => Ok(0),
            Node::Const { .. } => self.compile_const(mir, base),
            Node::Var { .. } => self.compile_var(mir, base),
            Node::Unary { .. } => self.compile_unary(mir, base),
            Node::Binary { .. } => self.compile_binary(mir, base),
            Node::Ternary { .. } => self.compile_ternary(mir, base),
        }
    }

    fn compile_const(&self, mir: &mut Mir, base: u8) -> Result<u8> {
        if let Node::Const { idx, .. } = &self {
            mir.load_const(reg(base), *idx);
            Ok(base)
        } else {
            unreachable!();
        }
    }

    fn load_var(mir: &mut Mir, dst: u8, loc: &Loc) -> u8 {
        match loc {
            Loc::Stack(idx) => mir.load_stack(reg(dst), *idx),
            Loc::Mem(idx) => mir.load_mem(reg(dst), *idx),
            Loc::Param(idx) => mir.load_param(reg(dst), *idx),
        };

        dst
    }

    /// Loaded and cache variables in Mem and Stack
    /// The basic logic is
    ///     1. At the encounter with a variable, load it into a temporary (cache) register
    ///     2. During the subsequent encounters, use the value in the register
    ///     3. After the last encounter, return the register to the pool of available registers
    fn compile_var(&self, mir: &mut Mir, base: u8) -> Result<u8> {
        if let Node::Var { sym, .. } = &self {
            let sym = sym.borrow();
            let dst = Self::load_var(mir, base, &sym.loc);

            Ok(dst)
        } else {
            unreachable!();
        }
    }

    fn compile_unary(&self, mir: &mut Mir, base: u8) -> Result<u8> {
        if let Node::Unary { op, arg, power, .. } = self {
            let dst = base + self.ershov_number() - 1;
            let r = arg.compile(mir, base)?;

            match op.as_str() {
                "neg" => mir.neg(reg(dst), reg(r)),
                "not" => mir.not(reg(dst), reg(r)),
                "abs" => mir.abs(reg(dst), reg(r)),
                "abs2" => mir.abs2(reg(dst), reg(r)),
                "times_i" => mir.times_i(reg(dst), reg(r)),
                "times_neg_i" => mir.times_neg_i(reg(dst), reg(r)),
                "root" => mir.root(reg(dst), reg(r)),
                "real_root" => mir.real_root(reg(dst), reg(r)),
                "square" => mir.square(reg(dst), reg(r)),
                "cube" => mir.cube(reg(dst), reg(r)),
                "recip" => mir.recip(reg(dst), reg(r)),
                "round" => mir.round(reg(dst), reg(r)),
                "floor" => mir.floor(reg(dst), reg(r)),
                "ceiling" => mir.ceiling(reg(dst), reg(r)),
                "trunc" => mir.trunc(reg(dst), reg(r)),
                "frac" => mir.frac(reg(dst), reg(r)),
                "_powi_" => mir.powi(reg(dst), reg(r), *power),
                "_call_" => mir.setup_call_unary(reg(r)),
                "real" => mir.real(reg(dst), reg(r)),
                "imaginary" => mir.imaginary(reg(dst), reg(r)),
                "conjugate" => mir.conjugate(reg(dst), reg(r)),
                "iszero" => mir.iszero(reg(dst), reg(r)),
                "isnotzero" => mir.isnotzero(reg(dst), reg(r)),
                _ => return Err(anyhow!("unary operator {:?} is not recognized", op)),
            };

            Ok(dst)
        } else {
            unreachable!();
        }
    }

    fn compile_binary(&self, mir: &mut Mir, base: u8) -> Result<u8> {
        if let Node::Binary {
            op,
            left,
            right,
            power,
            ..
        } = self
        {
            if mir.config.is_amd64() {
                if let Ok(dst) = self.load_math(mir, base, op, left, right) {
                    return Ok(dst);
                }

                if let Ok(dst) = self.load_const_math(mir, base, op, left, right) {
                    return Ok(dst);
                }
            }

            let (dst, l, r) = self.alloc(mir, base, left, right)?;

            match op {
                Operation::Plus => mir.plus(reg(dst), reg(l), reg(r)),
                Operation::Minus => mir.minus(reg(dst), reg(l), reg(r)),
                Operation::Times => mir.times(reg(dst), reg(l), reg(r)),
                Operation::Divide => mir.divide(reg(dst), reg(l), reg(r)),
                Operation::Op(s) => match s.as_str() {
                    "rem" => mir.fmod(reg(dst), reg(l), reg(r)),
                    "gt" => mir.gt(reg(dst), reg(l), reg(r)),
                    "geq" => mir.geq(reg(dst), reg(l), reg(r)),
                    "lt" => mir.lt(reg(dst), reg(l), reg(r)),
                    "leq" => mir.leq(reg(dst), reg(l), reg(r)),
                    "eq" => mir.eq(reg(dst), reg(l), reg(r)),
                    "neq" => mir.neq(reg(dst), reg(l), reg(r)),
                    "and" => mir.and(reg(dst), reg(l), reg(r)),
                    "or" => mir.or(reg(dst), reg(l), reg(r)),
                    "xor" => mir.xor(reg(dst), reg(l), reg(r)),
                    "min" => mir.min(reg(dst), reg(l), reg(r)),
                    "max" => mir.max(reg(dst), reg(l), reg(r)),
                    "complex" => mir.complex(reg(dst), reg(l), reg(r)),
                    "_powi_mod_" => mir.powi_mod(reg(dst), reg(l), *power, reg(r)),
                    "_call_" => mir.setup_call_binary(reg(l), reg(r)),
                    _ => return Err(anyhow!("binary operator {:?} is not recognized", op)),
                },
            };

            Ok(dst)
        } else {
            unreachable!();
        }
    }

    /// The children in decreasing Ershov order, so that the k-th (from 0) has `base` to
    /// `base + ershov - 1 - k` to itself, below the results before it, and leaves its own in the
    /// last of these; the first one's register is also `dst`.
    fn compile_ternary(&self, mir: &mut Mir, base: u8) -> Result<u8> {
        if let Node::Ternary {
            cond,
            left,
            right,
            ershov,
            ..
        } = self
        {
            let dst = base + ershov - 1;

            if dst >= mir.config.count_scratch() {
                return Err(anyhow!(
                    "the expression is too large (not enough scratch registers)."
                ));
            }

            let c: [&Node; 3] = [cond, left, right];
            let mut r = [0; 3];

            for (k, i) in Self::ternary_order(c).into_iter().enumerate() {
                r[i] = c[i].compile(mir, base + ershov - k as u8 - c[i].ershov_number())?;
            }

            mir.select(reg(dst), reg(r[0]), reg(r[1]), reg(r[2]));
            Ok(dst)
        } else {
            unreachable!();
        }
    }

    fn alloc(&self, mir: &mut Mir, base: u8, left: &Node, right: &Node) -> Result<(u8, u8, u8)> {
        let el = left.ershov_number();
        let er = right.ershov_number();
        let dst = base + self.ershov_number() - 1;

        let l;
        let r;

        if dst < mir.config.count_scratch() {
            if el == er {
                l = left.compile(mir, base + 1)?;
                r = right.compile(mir, base)?;
            } else if el > er {
                l = left.compile(mir, base)?;
                r = right.compile(mir, base)?;
            } else {
                r = right.compile(mir, base)?;
                l = left.compile(mir, base)?;
            }
        } else {
            return Err(anyhow!(
                "the expression is too large (not enough scratch registers)."
            ));
        }

        Ok((dst, l, r))
    }

    fn is_leaf_var(&self) -> bool {
        matches!(self, Node::Var { .. })
    }

    fn compile_leaf_var(&self) -> Option<Loc> {
        if let Node::Var { sym } = self {
            Some(sym.borrow().loc)
        } else {
            None
        }
    }

    fn load_math(
        &self,
        mir: &mut Mir,
        base: u8,
        op: &Operation,
        left: &Node,
        right: &Node,
    ) -> Result<u8> {
        let dst = base + self.ershov_number() - 1;

        if (op.is_plus() || op.is_minus() || op.is_times()
            || (op.is_divide() && !mir.config.is_complex()))    // because complex division uses re(Reg::Temp)
            && right.is_leaf_var()
        {
            let l = left.compile(mir, base)?;
            let t = right.compile_leaf_var().unwrap();

            match op {
                Operation::Plus => mir.plus_load(reg(dst), reg(l), t),
                Operation::Minus => mir.minus_load(reg(dst), reg(l), t),
                Operation::Times => mir.times_load(reg(dst), reg(l), t),
                Operation::Divide => mir.divide_load(reg(dst), reg(l), t),
                _ => unreachable!(),
            }
            return Ok(dst);
        }

        if (op.is_plus() || op.is_times()) && left.is_leaf_var() {
            let r = right.compile(mir, base)?;
            let t = left.compile_leaf_var().unwrap();

            match op {
                Operation::Plus => mir.plus_load(reg(dst), reg(r), t),
                Operation::Times => mir.times_load(reg(dst), reg(r), t),
                _ => unreachable!(),
            }
            return Ok(dst);
        }

        Err(anyhow!("cannot fuse!"))
    }

    pub fn is_leaf_const(&self) -> bool {
        matches!(self, Node::Const { .. })
    }

    fn compile_leaf_const(&self) -> Option<u32> {
        if let Node::Const { idx, .. } = self {
            Some(*idx)
        } else {
            None
        }
    }

    fn load_const_math(
        &self,
        mir: &mut Mir,
        base: u8,
        op: &Operation,
        left: &Node,
        right: &Node,
    ) -> Result<u8> {
        let dst = base + self.ershov_number() - 1;

        if (op.is_plus() || op.is_minus() || op.is_times() || op.is_divide())
            && right.is_leaf_const()
        {
            let l = left.compile(mir, base)?;
            let idx = right.compile_leaf_const().unwrap();

            match op {
                Operation::Plus => mir.plus_load_const(reg(dst), reg(l), idx),
                Operation::Minus => mir.minus_load_const(reg(dst), reg(l), idx),
                Operation::Times => mir.times_load_const(reg(dst), reg(l), idx),
                Operation::Divide => mir.divide_load_const(reg(dst), reg(l), idx),
                _ => unreachable!(),
            }
            return Ok(dst);
        }

        if (op.is_plus() || op.is_times()) && left.is_leaf_const() {
            let r = right.compile(mir, base)?;
            let idx = left.compile_leaf_const().unwrap();

            match op {
                Operation::Plus => mir.plus_load_const(reg(dst), reg(r), idx),
                Operation::Times => mir.times_load_const(reg(dst), reg(r), idx),
                _ => unreachable!(),
            }
            return Ok(dst);
        }

        Err(anyhow!("cannot fuse!"))
    }

    pub fn address(&self) -> Result<usize> {
        if let Node::Var { sym, .. } = &self {
            match sym.borrow().loc {
                Loc::Stack(idx) => Ok(idx as usize),
                _ => Err(anyhow!("only stack locations can be used for slicing.")),
            }
        } else {
            Err(anyhow!("Only stack variables have an address."))
        }
    }

    pub fn call_external(&self) -> Result<i32> {
        if let Node::Binary { op, right, .. } = self {
            if op.as_str() != "_call_" {
                return Err(anyhow!("external fun main node should be `_call_`"));
            }

            let r = right.as_int_const().unwrap();
            Ok(r)
        } else {
            unreachable!();
        }
    }

    pub fn is_const(&self, val_: f64) -> bool {
        if let Node::Const { val, .. } = self {
            return *val == val_;
        };
        false
    }

    pub fn as_const(&self) -> Option<f64> {
        if let Node::Const { val, .. } = self {
            Some(*val)
        } else {
            None
        }
    }

    pub fn as_int_const(&self) -> Option<i32> {
        if let Node::Const { val, .. } = self {
            if val.round() == *val && val.abs() < 16384.0 {
                Some(*val as i32)
            } else {
                None
            }
        } else {
            None
        }
    }

    pub fn is_binary(&self, op_: &str) -> bool {
        if let Node::Binary { op, .. } = self {
            return op.as_str() == op_;
        };
        false
    }

    pub fn is_unary(&self, op_: &str) -> bool {
        if let Node::Unary { op, .. } = self {
            return op.as_str() == op_;
        };
        false
    }

    pub fn is_imaginary_unit(&self) -> bool {
        if let Node::Binary {
            op, left, right, ..
        } = self
        {
            return op.as_str() == "complex" && left.is_const(0.0) && right.is_const(1.0);
        }
        false
    }

    pub fn is_neg_imaginary_unit(&self) -> bool {
        if let Node::Binary {
            op, left, right, ..
        } = self
        {
            return op.as_str() == "complex" && left.is_const(0.0) && right.is_const(-1.0);
        }
        false
    }

    pub fn arg(self) -> Option<Node> {
        if let Node::Unary { arg, .. } = self {
            Some(*arg)
        } else {
            None
        }
    }

    pub fn hashof_arg(&self) -> Option<u64> {
        if let Node::Unary { arg, .. } = self {
            Some(arg.hashof())
        } else {
            None
        }
    }

    pub fn arg_power(self) -> Option<(Node, i32)> {
        if let Node::Unary { arg, power, .. } = self {
            Some((*arg, power))
        } else {
            None
        }
    }

    pub fn locations(&self) -> HashSet<Loc> {
        match self {
            Node::Void | Node::Const { .. } => HashSet::new(),
            Node::Unary { arg, .. } => arg.locations(),
            Node::Binary { left, right, .. } => {
                let mut s1 = left.locations();
                let s2 = right.locations();
                s1.extend(s2);
                s1
            }
            Node::Ternary {
                cond, left, right, ..
            } => {
                let mut s = cond.locations();
                s.extend(left.locations());
                s.extend(right.locations());
                s
            }
            Node::Var { sym, .. } => {
                let mut s = HashSet::new();
                s.insert(sym.borrow().loc);
                s
            }
        }
    }

    pub fn subroutine(&self, args: &[Rc<RefCell<Symbol>>], n: &mut u8) -> Node {
        match self {
            Node::Void => Node::Void,
            Node::Unary {
                op,
                arg,
                power,
                ershov,
                h,
                w,
            } => Node::Unary {
                op: op.clone(),
                arg: Box::new(arg.subroutine(args, n)),
                power: *power,
                ershov: *ershov,
                h: *h,
                w: *w,
            },
            Node::Binary {
                op,
                left,
                right,
                power,
                ershov,
                h,
                w,
            } => {
                let left = left.subroutine(args, n);
                let right = right.subroutine(args, n);
                Node::Binary {
                    op: op.clone(),
                    left: Box::new(left),
                    right: Box::new(right),
                    power: *power,
                    ershov: *ershov,
                    h: *h,
                    w: *w,
                }
            }
            Node::Ternary {
                cond,
                left,
                right,
                ershov,
                h,
                w,
            } => Node::Ternary {
                // in the order of `topology` and `caller`
                cond: Box::new(cond.subroutine(args, n)),
                left: Box::new(left.subroutine(args, n)),
                right: Box::new(right.subroutine(args, n)),
                ershov: *ershov,
                h: *h,
                w: *w,
            },
            Node::Const { val, idx } => Node::Const {
                val: *val,
                idx: *idx,
            },
            Node::Var { .. } => {
                let v = Node::Var {
                    sym: args[*n as usize].clone(),
                };
                *n += 1;
                v
            }
        }
    }

    pub fn caller(&self, _mir: &mut Mir, locs: &mut Vec<Loc>) {
        match self {
            Node::Void | Node::Const { .. } => {}
            Node::Unary { arg, .. } => arg.caller(_mir, locs),
            Node::Binary { left, right, .. } => {
                left.caller(_mir, locs);
                right.caller(_mir, locs);
            }
            Node::Ternary {
                cond, left, right, ..
            } => {
                cond.caller(_mir, locs);
                left.caller(_mir, locs);
                right.caller(_mir, locs);
            }
            Node::Var { sym } => {
                let loc = sym.borrow().loc;
                locs.push(loc);
            }
        }
    }
}

impl fmt::Debug for Node {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Node::Void => write!(f, "void"),
            Node::Const { val, .. } => write!(f, "const {}", val),
            Node::Var { sym, .. } => write!(f, "var {:?}", sym.borrow()),
            Node::Unary { op, arg, .. } => write!(f, "{}({:?})", op.as_str(), arg),
            Node::Binary {
                op, left, right, ..
            } => write!(f, "{}({:?}, {:?})", op.as_str(), left, right),
            Node::Ternary {
                cond, left, right, ..
            } => write!(f, "ifelse({:?}, {:?}, {:?})", cond, left, right),
        }
    }
}
