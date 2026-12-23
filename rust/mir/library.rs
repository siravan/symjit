//! The MIRs of one application (`Application::mirs`): the shared MIR, and the copies some kernels
//! or `save` take instead of it. Each carries its own stack (`Mir::count_stack`).

use std::fmt;
use std::rc::Rc;

use super::Mir;

/// The kinds of MIR an application holds (`MirLibrary`)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MirKind {
    /// The MIR every kernel without its own compiles, and the interpreter runs
    /// (`Application::bytecode` shares it, or `MathShared`): complexified in a complex application.
    Shared,
    /// A complex application's MIR before complexification: the fast-complex kernels compile it
    /// (without `FastComplex`), and `save` writes it.
    Original,
    /// `promote` in compress mode: the MIR before the bridge pass, which `save` writes instead of
    /// the lowered one (`Builder::prepare_kernel_mirs`). Not complexified.
    Saved,
    /// `promote`: the MIR of the kernels with more registers (`Config::wants_wide_mir`,
    /// `Config::uses_wide_mir`), complexified as `Shared` is.
    Wide,
    /// `promote`, `fast_complex`: the fast-complex scalar kernel's own MIR
    /// (`Config::wants_fast_complex_mir`). Not complexified.
    FastComplex,
    /// `inline_math`: the SIMD kernel's MIR (a copy of `Wide` or `Shared`) with the math functions as
    /// funclets (`crate::libm::inline`). This and the next two exist only if the program calls one,
    /// and are not saved.
    MathSimd,
    /// `inline_math_all`: the same of `Shared`, for the scalar and fast kernels and the interpreter (in a
    /// complex application, instead of the fast-complex kernel)
    MathShared,
    /// `inline_math_all`: the same of `Wide`, for the scalar kernel that takes it
    MathWide,
}

impl MirKind {
    pub const ALL: [MirKind; 8] = [
        MirKind::Shared,
        MirKind::Original,
        MirKind::Saved,
        MirKind::Wide,
        MirKind::FastComplex,
        MirKind::MathSimd,
        MirKind::MathShared,
        MirKind::MathWide,
    ];
}

/// The MIRs of an application, at most one of each kind. They do not change once added: a MIR
/// is shared (`Rc`), e.g. `Shared` with the interpreter.
#[derive(Clone, Default)]
pub struct MirLibrary {
    mirs: [Option<Rc<Mir>>; MirKind::ALL.len()],
}

impl MirLibrary {
    pub fn new() -> MirLibrary {
        MirLibrary::default()
    }

    pub fn get(&self, kind: MirKind) -> Option<&Mir> {
        self.mirs[kind as usize].as_deref()
    }

    /// the MIR of `kind`, shared
    pub fn get_rc(&self, kind: MirKind) -> Option<Rc<Mir>> {
        self.mirs[kind as usize].clone()
    }

    pub fn contains(&self, kind: MirKind) -> bool {
        self.mirs[kind as usize].is_some()
    }

    /// adds `mir` as `kind`, returning the MIR it replaces
    pub fn insert(&mut self, kind: MirKind, mir: impl Into<Rc<Mir>>) -> Option<Rc<Mir>> {
        self.mirs[kind as usize].replace(mir.into())
    }

    /// takes the MIR of `kind` out (a copy if it is also shared elsewhere)
    pub fn remove(&mut self, kind: MirKind) -> Option<Mir> {
        self.mirs[kind as usize].take().map(Rc::unwrap_or_clone)
    }

    /// the MIRs held, in the order of `MirKind::ALL`
    pub fn iter(&self) -> impl Iterator<Item = (MirKind, &Mir)> {
        MirKind::ALL
            .into_iter()
            .filter_map(|kind| self.get(kind).map(|mir| (kind, mir)))
    }

    /// the shared MIR (every application has one after `Application::with_mir`)
    pub fn shared(&self) -> &Mir {
        self.get(MirKind::Shared)
            .expect("the application has no shared MIR")
    }
}

impl fmt::Debug for MirLibrary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut m = f.debug_map();
        for (kind, mir) in self.iter() {
            m.entry(&kind, &format!("{} instructions", mir.code.iter().count()));
        }
        m.finish()
    }
}
