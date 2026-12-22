use anyhow::Result;

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use super::config::Config;
use super::mir::Mir;
use super::node::Node;
use super::operation::Operation;
use super::statement::Statement;
use super::symbol::{Symbol, SymbolTable};
use super::topology::Topology;

//****************************************************//

#[derive(Debug, Clone)]
pub struct Block {
    pub stmts: Vec<Statement>,
    pub sym_table: SymbolTable,
    pub num_tmp: usize,
    pub calls: HashMap<(String, u64), Node>,
    pub shared: HashMap<u64, Node>, // the temporaries of `share`, by the hash of their value
    pub config: Config,
    pub topology: Topology,
}

impl Block {
    pub fn new(config: Config) -> Block {
        let sym_table = SymbolTable::new(&config);

        let mut args: Vec<Rc<RefCell<Symbol>>> = Vec::new();
        for i in 0..config.num_args() {
            let name = format!("__Arg{}", i);
            let sym = sym_table.find_sym(&name).unwrap();
            args.push(sym);
        }

        let topology = Topology::new(config.clone(), args);

        Block {
            stmts: Vec::new(),
            sym_table,
            num_tmp: 0,
            calls: HashMap::new(),
            shared: HashMap::new(),
            config,
            topology,
        }
    }

    pub fn clear(&mut self) {
        self.stmts.clear();
        self.sym_table.syms.clear();
    }

    // add_* functions create a new Statement

    pub fn add_label(&mut self, label: &str) {
        // A jump to this label with only labels after it jumps to where it would go anyway:
        // drop it, and with it its condition (e.g. the jump over an empty else part, whose
        // join takes a value computed before the if/else)
        if let Some(k) = self
            .stmts
            .iter()
            .rposition(|s| !matches!(s, Statement::Label { .. }))
            && let Statement::Branch { label: l } | Statement::BranchIf { label: l, .. } =
                &self.stmts[k]
            && l == label
        {
            self.stmts.remove(k);
        }

        self.stmts.push(Statement::Label {
            label: label.to_string(),
        });

        // calls.clear() is to fix a bug, where two similar calls in the different
        // branches of an if-then-else block were merged.
        self.calls.clear();
        self.shared.clear();
    }

    pub fn add_branch(&mut self, label: &str) {
        self.stmts.push(Statement::Branch {
            label: label.to_string(),
        });
        self.calls.clear();
        self.shared.clear();
    }

    pub fn add_branch_if(&mut self, cond: Node, label: &str, is_else: bool) {
        self.stmts.push(Statement::BranchIf {
            cond,
            label: label.to_string(),
            is_else,
        });
        self.calls.clear();
        self.shared.clear();
    }

    pub fn add_assign(&mut self, lhs: Node, rhs: Node) {
        // trimmed by `trim_statements`, after the common-subexpression elimination: the
        // temporaries `trim` introduces would hide shared subexpressions from it
        self.stmts.push(Statement::assign(lhs, rhs));
    }

    /*
     * trim_statements breaks up every expression tree the statements compile (`trim`: register
     * pressure, and function calls into Call statements): the right-hand sides of the
     * assignments, the arguments of a call through memory (`LoadArgs`) and the conditions of
     * the branches. The statements `trim` splits off go before the statement (a condition is
     * evaluated where it branches, the arguments before the call they are loaded for). It runs
     * after `eliminate`. The call cache is cleared at labels and branches, as it is when they
     * are added, so that calls in different branches are not merged.
     */
    pub fn trim_statements(&mut self) {
        let stmts = std::mem::take(&mut self.stmts);
        self.calls.clear();

        for s in stmts {
            match s {
                Statement::Assign { lhs, rhs, .. } => {
                    let rhs = self.process(rhs);
                    self.stmts.push(Statement::assign(lhs, rhs));
                }
                Statement::LoadArgs { args } => {
                    let args = args.into_iter().map(|arg| self.process(arg)).collect();
                    self.stmts.push(Statement::load_args(args));
                }
                Statement::BranchIf {
                    cond,
                    label,
                    is_else,
                } => {
                    let cond = self.process(cond);
                    self.stmts.push(Statement::BranchIf {
                        cond,
                        label,
                        is_else,
                    });
                    self.calls.clear();
                }
                Statement::Label { .. } | Statement::Branch { .. } => {
                    self.stmts.push(s);
                    self.calls.clear();
                }
                s => self.stmts.push(s),
            }
        }
    }

    /*
     * insert_yields adds a call to `_yield_` (lockstep evaluation, `lockstep.rs`) after the
     * statements that complete `every` expression nodes, outside branches and loops (see
     * `nested_statements`). The call is an ordinary function call, so no values stay in
     * registers across it. Returns the number of yield points.
     */
    #[cfg(feature = "async")]
    pub fn insert_yields(&mut self, every: usize, zero: Node) -> usize {
        let stmts = std::mem::take(&mut self.stmts);
        let nested = Self::nested_statements(&stmts);
        let mut weight = 0;
        let mut count = 0;

        for (k, s) in stmts.into_iter().enumerate() {
            match &s {
                Statement::Assign { rhs, .. } => weight += rhs.weightof() as usize,
                Statement::Call { arg, .. } => weight += arg.weightof() as usize,
                _ => {}
            }

            self.stmts.push(s);

            // between statements k and k + 1, both outside: a yield there runs on every
            // evaluation, once
            let outside = !nested[k] && !nested.get(k + 1).copied().unwrap_or(false);

            if outside && weight >= every {
                let arg = self.create_unary(Operation::new("_call_"), zero.clone());
                let lhs = self.create_tmp();
                self.stmts
                    .push(Statement::call(Operation::new("_yield_"), lhs, arg, 1));
                weight = 0;
                count += 1;
            }
        }

        count
    }

    pub fn load_args(&mut self, args: Vec<Node>) {
        self.stmts.push(Statement::load_args(args));
    }

    // **************** Compile the Block! *********************

    pub fn compile(&mut self, ir: &mut Mir, salt: Option<String>) -> Result<()> {
        if self.topology.enabled {
            self.topology.set_salt(salt);

            for stmt in self.stmts.iter_mut() {
                stmt.add_topology(&mut self.topology);
            }

            self.topology.prepare();
        }

        for stmt in self.stmts.iter_mut() {
            stmt.compile(ir, &mut self.topology)?;
        }

        Ok(())
    }

    pub fn compile_subroutines(&mut self, ir: &mut Mir) -> Result<()> {
        self.topology.compile(ir)
    }

    // create_* functions create a new Node

    pub fn create_mem(&mut self, name: &str) {
        self.sym_table.add_mem(name);
    }

    pub fn create_tmp(&mut self) -> Node {
        let name = format!("ψ{}", self.num_tmp);
        self.num_tmp += 1;
        self.create_tmp_named(&name)
    }

    pub fn create_tmp_named(&mut self, name: &str) -> Node {
        self.sym_table.add_stack(name);
        let sym = self.sym_table.find_sym(name).unwrap();

        Node::Var { sym }
    }

    pub fn var_exists(&self, name: &str) -> bool {
        self.sym_table.contains(name)
    }

    pub fn create_void(&mut self) -> Node {
        Node::create_void()
    }

    pub fn create_const(&mut self, val: f64, idx: u32) -> Node {
        Node::create_const(val, idx)
    }

    pub fn create_var(&mut self, sym: Rc<RefCell<Symbol>>) -> Node {
        Node::create_var(sym)
    }

    pub fn create_unary(&mut self, op: Operation, arg: Node) -> Node {
        Node::create_unary(op, arg, 1)
    }

    pub fn create_binary(&mut self, op: Operation, left: Node, right: Node) -> Node {
        Node::create_binary(op, left, right, 1)
    }

    pub fn create_powi(&mut self, arg: Node, power: i32) -> Node {
        Node::create_powi(arg, power)
    }

    pub fn create_modular_powi(&mut self, left: Node, right: Node, power: i32) -> Node {
        Node::create_modular_powi(left, right, power)
    }

    pub fn create_ifelse(&mut self, cond: Node, left: Node, right: Node) -> Node {
        Node::create_ifelse(cond, left, right)
    }

    /// `node` for an expression that reads it more than once (`Builder::create_sign`, ...): itself
    /// if it is a leaf, else a temporary it is assigned to. Copying the tree instead would double
    /// it at every level of a nested expression, before `eliminate` can share anything. Equal
    /// values get the same temporary (until a label or a branch, as `calls`), so that `eliminate`
    /// still finds the equal expressions made from them.
    pub fn share(&mut self, node: Node) -> Node {
        if matches!(node, Node::Void | Node::Const { .. } | Node::Var { .. }) {
            return node;
        }

        let h = node.hashof();

        if self.config.cse()
            && let Some(tmp) = self.shared.get(&h)
        {
            return tmp.clone();
        }

        let tmp = self.create_tmp();
        self.add_assign(tmp.clone(), node);
        self.shared.insert(h, tmp.clone());
        tmp
    }

    //******************* Tree Processing ***************************/
    fn process(&mut self, node: Node) -> Node {
        self.trim(node)
    }

    /*
     * trim breaks expressions to assure the ershov_number of the root does not
     * exceed the limit set by `count_scratch`.
     * By default, `count_scratch` is 14, which is set because of 16 XMM/YMM registers
     * Note that two registers (XMM0 and XMM1) are needed as temporary and for function calls
     */
    fn trim(&mut self, node: Node) -> Node {
        match node {
            Node::Void => Node::Void,
            Node::Const { val, idx } => Node::Const { val, idx },
            Node::Var { sym } => Node::Var { sym },
            Node::Unary { op, arg, power, .. } => self.trim_unary(op, *arg, power),
            Node::Binary {
                op,
                left,
                right,
                power,
                ..
            } => self.trim_binary(op, *left, *right, power),
            Node::Ternary {
                cond, left, right, ..
            } => self.trim_ternary(*cond, *left, *right),
        }
    }

    fn trim_unary(&mut self, op: Operation, arg: Node, power: i32) -> Node {
        let arg = self.trim(arg);

        if !self.config.is_intrinsic_unary(&op) {
            self.break_call_unary(op, arg)
        } else {
            Node::create_unary(op, arg, power)
        }
    }

    fn break_call_unary(&mut self, op: Operation, arg: Node) -> Node {
        let n = (op.as_str().to_string(), arg.hashof());

        if self.config.cse()
            && let Some(lhs) = self.calls.get(&n)
        {
            return lhs.clone();
        }

        let arg = self.create_unary(Operation::new("_call_"), arg);
        let lhs = self.create_tmp();
        self.stmts.push(Statement::call(op, lhs.clone(), arg, 1));
        self.calls.insert(n, lhs.clone());
        lhs
    }

    /// Each child needs at most `count_scratch` registers after its own trim; while the three
    /// together need more, the largest one is computed first, into a temporary.
    fn trim_ternary(&mut self, cond: Node, left: Node, right: Node) -> Node {
        let mut c = [self.trim(cond), self.trim(left), self.trim(right)];
        let count_scratch = self.config.count_scratch();

        while Node::calc_ershov_ternary([&c[0], &c[1], &c[2]]) > count_scratch {
            let k = Node::ternary_order([&c[0], &c[1], &c[2]])[0];

            if c[k].ershov_number() == 1 {
                break; // three leaves
            }

            let tmp = self.create_tmp();
            let node = std::mem::replace(&mut c[k], tmp.clone());
            self.stmts.push(Statement::assign(tmp, node));
        }

        let [cond, left, right] = c;
        Node::create_ifelse(cond, left, right)
    }

    fn trim_binary(&mut self, op: Operation, left: Node, right: Node, power: i32) -> Node {
        let left = self.trim(left);
        let right = self.trim(right);

        if !self.config.is_intrinsic_binary(&op) {
            return self.break_call_binary(op, left, right);
        }

        let count_scratch = self.config.count_scratch();

        if left.ershov_number() == count_scratch && right.ershov_number() == count_scratch {
            let l = self.create_tmp();
            let r = self.create_tmp();
            self.stmts.push(Statement::assign(l.clone(), left));
            self.stmts.push(Statement::assign(r.clone(), right));
            Node::create_binary(op, l, r, power)
        } else {
            Node::create_binary(op, left, right, power)
        }
    }

    pub fn break_call_binary(&mut self, op: Operation, left: Node, right: Node) -> Node {
        // The arguments in order: `f(x, y)` and `f(y, x)` are different calls. (The key was
        // `hash(left) ^ (hash(right) + 1)`, which merged them whenever both hashes were even,
        // and merged `f(x, x)` with `f(y, y)` half the time.)
        let n = (op.to_string(), Node::hash_call(&op, &left, &right));

        if self.config.cse()
            && let Some(lhs) = self.calls.get(&n)
        {
            return lhs.clone();
        }

        // `left` and `right` are trimmed (`trim_binary`): each needs at most `count_scratch`
        // registers, but the pair needs one more when both need that many. The right operand is
        // then computed first, into a temporary, as `trim_binary` does for an operation.
        let count_scratch = self.config.count_scratch();
        let right =
            if left.ershov_number() == count_scratch && right.ershov_number() == count_scratch {
                let r = self.create_tmp();
                self.stmts.push(Statement::assign(r.clone(), right));
                r
            } else {
                right
            };

        let arg = self.create_binary(Operation::new("_call_"), left, right);
        let lhs = self.create_tmp();
        self.stmts.push(Statement::call(op, lhs.clone(), arg, 2));
        self.calls.insert(n, lhs.clone());
        lhs
    }

    /*
     * eliminate performs common-subexpression-eliminaton
     * the actual CSE work is done in elimination_pass, which uses
     * a two-pass algorithm.
     * In the first pass, common subexpressions are identified.
     * In the second pass, the right side of statements are rewritten.
     */
    pub fn eliminate(&mut self) {
        for _ in 0..2 {
            if !self.elimination_pass() {
                return;
            }
        }
    }

    /*
     * nested_statements returns, for each statement, whether it lies inside a branch or a
     * loop: after a jump and before the later label it targets (skipped when the jump is
     * taken), or after a label and up to a later jump back to it (a loop body and its
     * condition). The other statements run once, in order, on every evaluation. This holds
     * whatever the order of the jumps and labels, e.g. an if/else without the jump over its
     * else part (`simd_branch` drops it, `translate_goto`), where counting labels against
     * jumps would put later branches at depth 0. A jump to a missing label counts everything
     * after it as nested.
     */
    fn nested_statements(stmts: &[Statement]) -> Vec<bool> {
        let mut labels: HashMap<&str, usize> = HashMap::new();

        for (i, s) in stmts.iter().enumerate() {
            if let Statement::Label { label } = s {
                labels.insert(label.as_str(), i);
            }
        }

        // +1 where a nested range starts, -1 after it ends
        let mut edges = vec![0i32; stmts.len() + 1];

        for (i, s) in stmts.iter().enumerate() {
            if let Statement::Branch { label } | Statement::BranchIf { label, .. } = s {
                let (first, end) = match labels.get(label.as_str()) {
                    Some(&j) if j > i => (i + 1, j),
                    Some(&j) => (j + 1, i + 1),
                    None => (i + 1, stmts.len()),
                };
                edges[first] += 1;
                edges[end] -= 1;
            }
        }

        let mut depth = 0;

        edges[..stmts.len()]
            .iter()
            .map(|e| {
                depth += e;
                depth > 0
            })
            .collect()
    }

    pub fn elimination_pass(&mut self) -> bool {
        if !self.config.cse() {
            return false;
        }

        // first-pass
        let mut stmts = std::mem::take(&mut self.stmts);

        let mut hs: HashSet<u64> = HashSet::new(); // hash-value-set to find collision
        let mut cs: HashMap<u64, (Node, Node)> = HashMap::new(); // collision set as (lhs, rhs)

        // only the statements outside branches and loops are searched
        let nested = Self::nested_statements(&stmts);

        for (k, s) in stmts.iter_mut().enumerate() {
            match s {
                Statement::Assign { rhs, .. } if !nested[k] => {
                    self.find_cse(&mut hs, &mut cs, rhs);
                }
                Statement::Call { arg, .. } if !nested[k] => {
                    self.find_cse(&mut hs, &mut cs, arg);
                }
                _ => {}
            }
        }

        if cs.is_empty() {
            // self.stmts = stmts.drain(..).collect();
            self.stmts = std::mem::take(&mut stmts);
            return false;
        }

        // println!("{} sub-expressions found.", cs.len());

        let mut ls: HashSet<u64> = HashSet::new(); // a set of common subexpression lhs which are added to self.stmts

        // second-pass: only the statements outside branches and loops, where the first pass
        // looked, are rewritten. A common subexpression is assigned at its first rewritten
        // occurrence; inside a branch that assignment would not run when the branch is not
        // taken, and the later occurrences would read an unset temporary.
        for (k, s) in stmts.into_iter().enumerate() {
            match s {
                Statement::Assign { lhs, rhs, topo } if !nested[k] => {
                    let rhs = self.rewrite_cse(&cs, &mut ls, rhs);
                    self.stmts.push(Statement::Assign { lhs, rhs, topo });
                }
                Statement::Call {
                    op,
                    lhs,
                    arg,
                    num_args,
                } if !nested[k] => {
                    let arg = self.rewrite_cse(&cs, &mut ls, arg);
                    self.stmts.push(Statement::Call {
                        op,
                        lhs,
                        arg,
                        num_args,
                    });
                }
                Statement::Label { label } => {
                    self.stmts.push(Statement::Label { label });
                }
                Statement::Branch { label } => {
                    self.stmts.push(Statement::Branch { label });
                }
                Statement::BranchIf {
                    cond,
                    label,
                    is_else,
                } => {
                    let cond = if !nested[k] {
                        self.rewrite_cse(&cs, &mut ls, cond)
                    } else {
                        cond
                    };
                    self.stmts.push(Statement::BranchIf {
                        cond,
                        label,
                        is_else,
                    });
                }
                s @ (Statement::Assign { .. } | Statement::Call { .. }) => self.stmts.push(s),
                Statement::LoadArgs { args } => {
                    self.stmts.push(Statement::LoadArgs { args });
                }
            }
        }

        true
    }

    fn find_cse(
        &mut self,
        hs: &mut HashSet<u64>,
        cs: &mut HashMap<u64, (Node, Node)>,
        node: &mut Node,
    ) {
        if node.weightof() >= 5 && !node.is_unary("_call_") && !node.is_binary("_call_") {
            let h = node.hashof();

            if hs.contains(&h) {
                // collision detected!
                cs.entry(h).or_insert_with(|| {
                    let lhs = self.create_tmp();
                    (lhs, node.clone())
                });
            } else {
                hs.insert(h);
            };
        }

        if let Node::Ternary {
            cond, left, right, ..
        } = node
        {
            for n in [cond, left, right] {
                self.find_cse(hs, cs, n);
            }
            return;
        }

        if let Some(n) = node.first() {
            self.find_cse(hs, cs, n)
        };

        if let Some(n) = node.second() {
            self.find_cse(hs, cs, n)
        };
    }

    fn rewrite_cse(
        &mut self,
        cs: &HashMap<u64, (Node, Node)>,
        ls: &mut HashSet<u64>,
        node: Node,
    ) -> Node {
        if node.weightof() < 5 {
            return node;
        }

        self.common_subexpr(cs, ls, node.hashof())
            .unwrap_or_else(|| self.rewrite_children(cs, ls, node))
    }

    fn common_subexpr(
        &mut self,
        cs: &HashMap<u64, (Node, Node)>,
        ls: &mut HashSet<u64>,
        h: u64,
    ) -> Option<Node> {
        if let Some((lhs, rhs)) = cs.get(&h) {
            let k = &lhs.hashof();

            if !ls.contains(k) {
                ls.insert(*k);
                // the common subexpressions nested in rhs are replaced as well (their
                // assignments are pushed first); otherwise each pass of `eliminate`
                // would share only one more level of a deeply nested expression
                let rhs = self.rewrite_children(cs, ls, rhs.clone());
                self.stmts.push(Statement::assign(lhs.clone(), rhs));
            }

            return Some(lhs.clone());
        }

        None
    }

    /// rewrite_cse applied to the children of `node`, but not to `node` itself (one that is no
    /// common subexpression, or the right-hand side of one, which would otherwise match itself).
    fn rewrite_children(
        &mut self,
        cs: &HashMap<u64, (Node, Node)>,
        ls: &mut HashSet<u64>,
        node: Node,
    ) -> Node {
        match node {
            Node::Unary { op, arg, power, .. } => {
                let arg = self.rewrite_cse(cs, ls, *arg);
                Node::create_unary(op, arg, power)
            }
            Node::Binary {
                op,
                left,
                right,
                power,
                ..
            } => {
                let left = self.rewrite_cse(cs, ls, *left);
                let right = self.rewrite_cse(cs, ls, *right);
                Node::create_binary(op, left, right, power)
            }
            Node::Ternary {
                cond, left, right, ..
            } => {
                let cond = self.rewrite_cse(cs, ls, *cond);
                let left = self.rewrite_cse(cs, ls, *left);
                let right = self.rewrite_cse(cs, ls, *right);
                Node::create_ifelse(cond, left, right)
            }
            node => node,
        }
    }
}
