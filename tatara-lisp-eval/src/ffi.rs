//! FFI — register Rust functions as callable Lisp procedures.
//!
//! Two registration modes:
//!
//!   - **Raw** (`Interpreter::register_fn`): you receive `&[Value]` and
//!     pick values out yourself. Most flexible, no marshalling overhead.
//!     Appropriate for primitives that need to inspect arg kinds
//!     directly or handle variadic arguments.
//!
//!   - **Typed** (`Interpreter::register_typed{0,1,2,3,4}`): you declare
//!     Rust arg + return types; the runtime marshals `Value` ↔ Rust
//!     types via the `FromValue` and `IntoValue` traits. Arity is
//!     inferred from the Rust signature. This is the common-case API
//!     for embedder code.
//!
//! Values that need to cross the FFI boundary unchanged (e.g., opaque
//! host handles) can be wrapped in `Value::Foreign(Arc<dyn Any>)` and
//! downcast in the native fn body.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tatara_lisp::Span;

use crate::error::{EvalError, Result};
use crate::value::Value;
use crate::vm::Budget;

/// How many arguments a registered function accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arity {
    Exact(usize),
    AtLeast(usize),
    Range(usize, usize),
    Any,
}

impl Arity {
    /// Check `got` against this arity; returns `Ok(())` or a reason string.
    pub fn check(&self, got: usize) -> std::result::Result<(), String> {
        match *self {
            Self::Exact(n) if got == n => Ok(()),
            Self::Exact(n) => Err(format!("expected exactly {n}, got {got}")),
            Self::AtLeast(n) if got >= n => Ok(()),
            Self::AtLeast(n) => Err(format!("expected at least {n}, got {got}")),
            Self::Range(lo, hi) if got >= lo && got <= hi => Ok(()),
            Self::Range(lo, hi) => Err(format!("expected {lo}..={hi}, got {got}")),
            Self::Any => Ok(()),
        }
    }
}

/// A native Rust function the host has registered. Parameterized over the
/// host context type `H` so the callable can read/write host state.
///
/// The simple flavor — no access to the function registry. Use this for
/// primitives that operate purely on `Value` arguments. For higher-order
/// primitives (`map`, `filter`, `fold`, ...) that need to invoke a
/// callable `Value`, register via `Interpreter::register_higher_order_fn`
/// instead — the host then receives a `Caller` it can use to call back
/// into the eval loop.
pub trait NativeCallable<H>: Send + Sync + 'static {
    fn call(&self, args: &[Value], host: &mut H, call_span: Span) -> Result<Value>;
}

impl<H, F> NativeCallable<H> for F
where
    F: Fn(&[Value], &mut H, Span) -> Result<Value> + Send + Sync + 'static,
{
    fn call(&self, args: &[Value], host: &mut H, call_span: Span) -> Result<Value> {
        (self)(args, host, call_span)
    }
}

/// A native Rust primitive that receives its arguments **by value**.
///
/// ## Why a second shape rather than widening `NativeCallable`
///
/// [`NativeCallable`] hands out a borrowed `&[Value]`, and that one
/// signature decides the runtime's whole memory story. A borrowed slice is
/// a live second reference to every `Arc` payload it names, so
/// `Arc::get_mut` / `Arc::try_unwrap` **cannot succeed inside a primitive**
/// — not "usually fails", cannot. Every copy-on-write update is therefore
/// an unconditional full copy, whether or not anyone else can still observe
/// the old value. `hash-map-set` was the measured instance: an O(n)
/// `HashMap` clone per insert at every size.
///
/// Taking `Vec<Value>` **moves** the arguments in. A primitive whose
/// argument happens to be the only reference to its payload can mutate that
/// payload in place; one whose argument is shared still copies. The
/// difference is read off the refcount at run time, so nothing has to be
/// proved statically and no program changes meaning.
///
/// ## This is a parallel path, deliberately
///
/// 243 `register_fn` call sites across this workspace keep compiling
/// untouched. Reach for `register_owned_fn` when a primitive **builds a new
/// heap value out of an argument's heap value** — that is the whole class
/// that can profit. A primitive that only reads its arguments gains nothing
/// and should stay on [`NativeCallable`], where the borrow documents that it
/// consumes nothing.
///
/// ## An owned primitive must not park
///
/// [`Park`](crate::vm::run::Park)'s contract is that a parking primitive has
/// consumed nothing, because the parked call is re-executed from the top. This
/// signature consumes its arguments by taking them — so the contract is
/// unsatisfiable here, not merely hard to honour. That is what lets the VM
/// skip preserving an owned call's arguments for a retry (`Vm::do_call`), and
/// skipping that copy is what makes the uniqueness visible at all. A parking
/// primitive belongs on `register_awaitable_fn`, whose two phases exist for
/// exactly this reason; one that calls [`crate::vm::Vm::park`] from here gets
/// [`crate::vm::run::VmError::ParkContract`] rather than a silently corrupted
/// retry.
pub trait OwnedCallable<H>: Send + Sync + 'static {
    fn call(&self, args: Vec<Value>, host: &mut H, call_span: Span) -> Result<Value>;
}

impl<H, F> OwnedCallable<H> for F
where
    F: Fn(Vec<Value>, &mut H, Span) -> Result<Value> + Send + Sync + 'static,
{
    fn call(&self, args: Vec<Value>, host: &mut H, call_span: Span) -> Result<Value> {
        (self)(args, host, call_span)
    }
}

/// Move a fixed-arity argument list out of the `Vec` an [`OwnedCallable`] is
/// handed.
///
/// `apply` has already checked the arity against the registration, so the
/// error arm is unreachable through the interpreter — but it is a typed error
/// rather than a panic, because "unreachable" is a claim about a call path and
/// this function is reachable from anywhere in the crate.
pub(crate) fn owned_args<const N: usize>(
    who: &'static str,
    args: Vec<Value>,
    sp: Span,
) -> Result<[Value; N]> {
    let got = args.len();
    args.try_into().map_err(|_| {
        EvalError::native_fn(
            Arc::<str>::from(who),
            format!("expected exactly {N} args, got {got}"),
            sp,
        )
    })
}

/// A higher-order Rust primitive — receives a `Caller` so it can invoke
/// `Value::Closure` / `Value::NativeFn` arguments back into the eval loop.
/// Used by `map`, `filter`, `fold`, `for-each`, and friends.
pub trait HigherOrderCallable<H>: Send + Sync + 'static {
    fn call(
        &self,
        args: &[Value],
        host: &mut H,
        caller: &Caller<H>,
        call_span: Span,
    ) -> Result<Value>;
}

impl<H, F> HigherOrderCallable<H> for F
where
    F: Fn(&[Value], &mut H, &Caller<H>, Span) -> Result<Value> + Send + Sync + 'static,
{
    fn call(
        &self,
        args: &[Value],
        host: &mut H,
        caller: &Caller<H>,
        call_span: Span,
    ) -> Result<Value> {
        (self)(args, host, caller, call_span)
    }
}

/// Handle that a higher-order primitive uses to invoke a callable `Value`
/// back into the eval loop. Holds borrows of the eval-time read-only
/// state — the function registry and the macro expander. `apply_value`
/// dispatches through whichever `Value` kind the callee is (`Closure`,
/// `NativeFn`, `HigherOrderFn`).
///
/// Construction is private — `Caller` only ever appears via
/// `HigherOrderCallable::call`, so primitives can only obtain one for the
/// duration of the call they're servicing.
pub struct Caller<'a, H> {
    pub(crate) registry: &'a FnRegistry<H>,
    pub(crate) expander: &'a tatara_lisp::SpannedExpander,
    vm: std::cell::Cell<Option<Box<crate::vm::Vm>>>,
}

pub(crate) struct Reentrant<'a, H> {
    caller: Caller<'a, H>,
    host: &'a mut H,
    env: &'a crate::env::Env,
}

impl<'a, H: 'static> Reentrant<'a, H> {
    pub(crate) fn new(
        registry: &'a FnRegistry<H>,
        expander: &'a tatara_lisp::SpannedExpander,
        host: &'a mut H,
        env: &'a crate::env::Env,
    ) -> Self {
        Self {
            caller: Caller::new(registry, expander),
            host,
            env,
        }
    }
}

impl<H: 'static> crate::observe::Reentry for Reentrant<'_, H> {
    fn lookup(&self, name: &str) -> Option<Value> {
        self.env.lookup(name)
    }

    fn apply(&mut self, callee: &Value, args: Vec<Value>, at: Span) -> Result<Value> {
        self.caller.apply_value(callee, args, self.host, at)
    }

    fn catch(&mut self, error: crate::error::EvalError) -> Result<Value> {
        if !error.is_catchable() {
            return Err(error);
        }
        self.caller.registry.unwind.clear();
        Ok(error.caught_value())
    }
}

impl<'a, H: 'static> Caller<'a, H> {
    pub(crate) fn new(
        registry: &'a FnRegistry<H>,
        expander: &'a tatara_lisp::SpannedExpander,
    ) -> Self {
        Self {
            registry,
            expander,
            vm: std::cell::Cell::new(None),
        }
    }

    /// Apply a callable `Value` to `args` against this caller's registry.
    /// Mirrors the eval loop's `apply` precisely — closures get a fresh
    /// frame; native fns dispatch through the registry; higher-order
    /// fns receive a fresh `Caller` of their own.
    ///
    /// A VM-compiled closure runs on a VM this caller keeps for every call
    /// it makes, so a `map` over a million elements reuses one operand stack
    /// and one global cache rather than lifting the closure to the
    /// tree-walker a million times.
    pub fn apply_value(
        &self,
        callee: &Value,
        args: Vec<Value>,
        host: &mut H,
        call_span: Span,
    ) -> Result<Value> {
        if let Value::Foreign(any) = callee {
            if let Ok(cc) = Arc::clone(any).downcast::<crate::vm::run::CompiledClosure>() {
                let mut vm = self
                    .vm
                    .take()
                    .unwrap_or_else(|| Box::new(crate::vm::Vm::for_callbacks()));
                let out = crate::eval::call_compiled(
                    &cc,
                    args,
                    call_span,
                    self.registry,
                    self.expander,
                    host,
                    &mut vm,
                );
                self.vm.set(Some(vm));
                return waited_for(out, call_span);
            }
        }
        let out = crate::eval::apply_external(
            callee,
            args,
            call_span,
            self.registry,
            self.expander,
            host,
        );
        if matches!(callee, Value::NativeFn(_)) {
            return out;
        }
        waited_for(out, call_span)
    }

    /// Borrow the macro expander — primitives like `macroexpand-1`
    /// look up registered macros through this handle.
    pub fn expander(&self) -> &tatara_lisp::SpannedExpander {
        self.expander
    }

    /// Convenience: call a unary callable with one arg. Errors with a
    /// canonical message if the callee is not a procedure.
    pub fn call1(&self, f: &Value, x: Value, host: &mut H, span: Span) -> Result<Value> {
        waited_for(self.apply_value(f, vec![x], host, span), span)
    }

    /// Convenience: call a binary callable with two args.
    pub fn call2(&self, f: &Value, a: Value, b: Value, host: &mut H, span: Span) -> Result<Value> {
        waited_for(self.apply_value(f, vec![a, b], host, span), span)
    }
}

fn waited_for(out: Result<Value>, at: Span) -> Result<Value> {
    match out {
        Ok(v) if crate::vm::Vm::is_park(&v) || crate::vm::run::handed(&v).is_some() => {
            Err(crate::eval::waits_in_callback(None, at))
        }
        out => out,
    }
}

/// One registered callable. Internal storage; primitives don't see this.
/// `Arc` (not `Box`) so the apply path can clone the callable out of the
/// registry borrow before invoking it — letting `apply()` hold `&mut
/// Interpreter` while a higher-order primitive runs (which lets that
/// primitive re-enter the dispatch path with the same Interpreter).
/// A primitive that may have to wait, split so that **waiting cannot
/// consume**.
///
/// ## Why two phases
///
/// A one-phase parking primitive — one that inspects the host, decides it
/// cannot proceed, and returns [`crate::vm::Vm::park`] — carries a contract
/// the VM cannot check: it must not have consumed anything, because the
/// parked call is *re-executed from the top*. Take-then-park loses whatever
/// was taken.
///
/// That contract is exactly the kind that holds until the first interesting
/// case. A selective `receive` is the interesting case: it takes a message,
/// finds it does not match the pattern, and must wait — and the natural
/// implementation of that loses the message on every non-match.
///
/// Splitting the primitive in two removes the possibility rather than
/// warning about it. [`AwaitableCallable::ready`] gets `&H` — an immutable
/// borrow — so **it cannot mutate the host at all**; the compiler rejects
/// the attempt. [`AwaitableCallable::call`] gets `&mut H` and is invoked
/// only once `ready` has said yes, so it never has a reason to park.
///
/// Take-then-park is not discouraged here. It does not typecheck.
pub trait AwaitableCallable<H>: Send + Sync + 'static {
    /// May this call proceed? Answered against an **immutable** host.
    ///
    /// Return `false` to park the calling process. The VM restores the stack
    /// and retries the call later.
    fn ready(&self, args: &[Value], host: &H) -> bool;

    /// Do the work. Called only when [`Self::ready`] returned `true`.
    fn call(&self, args: &[Value], host: &mut H, call_span: Span) -> Result<Value>;
}

/// The ergonomic form: a pair of closures.
pub struct Awaitable<R, C> {
    pub ready: R,
    pub call: C,
}

impl<H, R, C> AwaitableCallable<H> for Awaitable<R, C>
where
    R: Fn(&[Value], &H) -> bool + Send + Sync + 'static,
    C: Fn(&[Value], &mut H, Span) -> Result<Value> + Send + Sync + 'static,
{
    fn ready(&self, args: &[Value], host: &H) -> bool {
        (self.ready)(args, host)
    }
    fn call(&self, args: &[Value], host: &mut H, call_span: Span) -> Result<Value> {
        (self.call)(args, host, call_span)
    }
}

pub(crate) enum FnImpl<H> {
    Native(Arc<dyn NativeCallable<H>>),
    Owned(Arc<dyn OwnedCallable<H>>),
    Higher(Arc<dyn HigherOrderCallable<H>>),
    Awaitable(Arc<dyn AwaitableCallable<H>>),
}

impl<H> FnImpl<H> {
    #[allow(clippy::match_same_arms)]
    fn addr(&self) -> usize {
        match self {
            Self::Native(f) => Arc::as_ptr(f).cast::<()>() as usize,
            Self::Owned(f) => Arc::as_ptr(f).cast::<()>() as usize,
            Self::Higher(f) => Arc::as_ptr(f).cast::<()>() as usize,
            Self::Awaitable(f) => Arc::as_ptr(f).cast::<()>() as usize,
        }
    }
}

static NEXT_REVISION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl<H> Clone for FnImpl<H> {
    fn clone(&self) -> Self {
        match self {
            Self::Native(f) => Self::Native(Arc::clone(f)),
            Self::Owned(f) => Self::Owned(Arc::clone(f)),
            Self::Higher(f) => Self::Higher(Arc::clone(f)),
            Self::Awaitable(f) => Self::Awaitable(Arc::clone(f)),
        }
    }
}

impl<H> FnImpl<H> {
    /// May a call into this callable return the park sentinel
    /// ([`crate::vm::Vm::park`])?
    ///
    /// The VM preserves a copy of a call's arguments so it can rebuild the
    /// operand stack if the call parks and has to be retried. That copy is
    /// also a live second reference to every argument for the whole call —
    /// which is precisely what stops an owned primitive from ever seeing an
    /// unaliased argument. So the VM asks this first and only pays when the
    /// answer is yes.
    ///
    /// **Only `Owned` answers `false`, and the reason is the signature, not
    /// the body.** [`Park`](crate::vm::run::Park)'s contract is that a parking
    /// primitive *must have consumed nothing*, because the call is re-executed
    /// from the top. An [`OwnedCallable`] receives `Vec<Value>` **by value**:
    /// it has consumed its arguments before its first line runs. So a parking
    /// owned primitive is not merely discouraged, it cannot satisfy the
    /// contract, and skipping its retry copy costs nothing that was reachable.
    ///
    /// The three other shapes all answer `true`, `Native` included — an
    /// earlier version of this reasoned from "no [`Caller`], so it cannot
    /// reach the eval loop" and got `Native` wrong. [`crate::vm::Vm::park`] is
    /// public, and `vm::run::tests::install_parking_prim` registers a parking
    /// primitive through `register_fn` today. Reachability of the *eval loop*
    /// was never the question; reachability of `Vm::park` is, and only the
    /// owned signature settles it.
    pub(crate) fn may_park(&self) -> bool {
        match self {
            Self::Owned(_) => false,
            Self::Native(_) | Self::Higher(_) | Self::Awaitable(_) => true,
        }
    }
}

/// Registry of registered native functions for an `Interpreter<H>`.
pub(crate) struct FnRegistry<H> {
    entries: Vec<FnEntry<H>>,
    index: Arc<crate::fasthash::FastMap<Arc<str>, usize>>,
    revision: u64,
    operators: [usize; crate::vm::op::Arith::COUNT],
    pub(crate) words: Option<crate::words::Live>,
    /// The host's interrupt: once set, the next evaluation step returns
    /// [`crate::EvalError::Halted`]. Shared by clones, since a fork is the
    /// same running program. See `Interpreter::set_interrupt`.
    pub(crate) halt: Arc<std::sync::atomic::AtomicBool>,
    /// The tree-walker's execution budget and what this run has spent of it.
    /// See [`Meter`].
    pub(crate) meter: Meter,
    /// The host's call observer, if any. Shared by clones: a fork is watched
    /// by whoever watched its parent. See [`crate::observe`].
    pub(crate) observer: Option<Arc<dyn crate::observe::CallObserver>>,
    /// The frames the last error unwound through. Not shared by clones.
    pub(crate) unwind: crate::observe::Unwind,
    /// Early reuse is on (`Interpreter::set_early_reuse`). Off by default.
    pub(crate) early_reuse: bool,
    /// Each closure's last reads, computed once. Shared by clones.
    pub(crate) reuse: Arc<crate::reuse::Cache>,
}

/// A [`Budget`] and the two counters that spend it.
///
/// **Not shared by clones.** A fork is a new incarnation and gets the whole
/// budget again, which is what a test runner giving each test a clean slate
/// and a supervisor restarting a child both want. The interrupt flag, by
/// contrast, IS shared: it is the host stopping the program, not the program
/// running out.
///
/// The counters are atomics only so the registry stays `Sync`; one
/// interpreter runs on one thread, so `Relaxed` load-then-store is exact and
/// costs a plain load and store.
pub(crate) struct Meter {
    pub(crate) budget: Budget,
    depth: AtomicUsize,
    spent: AtomicUsize,
}

impl Meter {
    pub(crate) fn new(budget: Budget) -> Self {
        Self {
            budget,
            depth: AtomicUsize::new(0),
            spent: AtomicUsize::new(0),
        }
    }

    pub(crate) fn spent(&self) -> usize {
        self.spent.load(Ordering::Relaxed)
    }

    pub(crate) fn set_spent(&self, spent: usize) {
        self.spent.store(spent, Ordering::Relaxed);
    }

    /// Enter one non-tail closure call. The guard leaves it on drop, on every
    /// exit path, `?` included.
    pub(crate) fn enter(&self, at: Span) -> crate::error::Result<DepthGuard<'_>> {
        let depth = self.depth.load(Ordering::Relaxed) + 1;
        if let Some(limit) = self.budget.max_depth {
            if depth > limit {
                return Err(crate::EvalError::BudgetExceeded {
                    dimension: crate::error::BudgetDimension::Depth,
                    limit,
                    function: None,
                    at,
                });
            }
        }
        self.depth.store(depth, Ordering::Relaxed);
        Ok(DepthGuard(&self.depth))
    }
}

/// Leaves the call [`Meter::enter`] entered.
pub(crate) struct DepthGuard<'a>(&'a AtomicUsize);

impl Drop for DepthGuard<'_> {
    fn drop(&mut self) {
        self.0
            .store(self.0.load(Ordering::Relaxed) - 1, Ordering::Relaxed);
    }
}

pub(crate) struct FnEntry<H> {
    pub name: Arc<str>,
    /// Kept for future registry introspection — arity checking at call
    /// time uses the copy on `Value::NativeFn` for a quicker path.
    #[allow(dead_code)]
    pub arity: Arity,
    pub callable: FnImpl<H>,
}

// Hand-written rather than derived: `#[derive(Clone)]` on a generic struct
// adds a `H: Clone` bound, and `H` is the embedder's host type, which has no
// reason to be cloneable. Nothing here actually holds an `H` — the callables
// are `Arc<dyn …>` — so the bound would be a derive artefact that blocks every
// real embedder from forking an interpreter.
impl<H> Clone for FnEntry<H> {
    fn clone(&self) -> Self {
        Self {
            name: Arc::clone(&self.name),
            arity: self.arity,
            callable: self.callable.clone(),
        }
    }
}

impl<H> Clone for FnRegistry<H> {
    fn clone(&self) -> Self {
        Self {
            entries: self.entries.clone(),
            index: Arc::clone(&self.index),
            revision: self.revision,
            operators: self.operators,
            words: self.words.clone(),
            halt: Arc::clone(&self.halt),
            meter: Meter::new(self.meter.budget),
            observer: self.observer.clone(),
            unwind: crate::observe::Unwind::default(),
            early_reuse: self.early_reuse,
            reuse: Arc::clone(&self.reuse),
        }
    }
}

impl<H> Default for FnRegistry<H> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            index: Arc::default(),
            revision: 0,
            operators: [0; crate::vm::op::Arith::COUNT],
            words: None,
            halt: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            meter: Meter::new(Budget::tree_walker_default()),
            observer: None,
            unwind: crate::observe::Unwind::default(),
            early_reuse: false,
            reuse: Arc::default(),
        }
    }
}

impl<H> FnRegistry<H> {
    /// One evaluation step: `Err(Halted)` once the host has interrupted this
    /// program, `Err(BudgetExceeded)` once it has spent its fuel.
    #[inline]
    pub(crate) fn step(&self, at: Span) -> crate::error::Result<()> {
        if self.halt.load(Ordering::Relaxed) {
            return Err(crate::EvalError::Halted);
        }
        let spent = self.meter.spent.load(Ordering::Relaxed) + 1;
        self.meter.spent.store(spent, Ordering::Relaxed);
        match self.meter.budget.fuel {
            Some(limit) if spent > limit => Err(crate::EvalError::BudgetExceeded {
                dimension: crate::error::BudgetDimension::Fuel,
                limit,
                function: None,
                at,
            }),
            _ => Ok(()),
        }
    }

    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn insert(&mut self, entry: FnEntry<H>) {
        self.revision = NEXT_REVISION.fetch_add(1, Ordering::Relaxed);
        if let Some(&at) = self.index.get(&*entry.name) {
            self.entries[at] = entry;
        } else {
            Arc::make_mut(&mut self.index).insert(Arc::clone(&entry.name), self.entries.len());
            self.entries.push(entry);
        }
    }

    pub(crate) fn lookup(&self, name: &str) -> Option<&FnEntry<H>> {
        self.index.get(name).map(|&at| &self.entries[at])
    }

    pub(crate) fn addr_of(&self, name: &str) -> usize {
        self.lookup(name).map_or(0, |e| e.callable.addr())
    }

    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    pub(crate) fn adopt_operators(&mut self) {
        for kind in crate::vm::op::Arith::CORE {
            self.operators[kind as usize] =
                self.lookup(kind.name()).map_or(0, |e| e.callable.addr());
        }
    }

    /// Adopt the function registered under `kind`'s name as the one that
    /// runs in place: `false` when nothing is registered under it.
    pub(crate) fn adopt_operator(&mut self, kind: crate::vm::op::Arith) -> bool {
        let addr = self.addr_of(kind.name());
        self.operators[kind as usize] = addr;
        addr != 0
    }

    pub(crate) fn operators_intact(&self) -> [bool; crate::vm::op::Arith::COUNT] {
        crate::vm::op::Arith::ALL.map(|kind| {
            let adopted = self.operators[kind as usize];
            adopted != 0
                && self
                    .lookup(kind.name())
                    .is_some_and(|e| e.callable.addr() == adopted)
        })
    }
}

// ── Typed marshalling ──────────────────────────────────────────────────

/// Convert from a Lisp `Value` into a Rust value. Implemented for the
/// common primitive types and for `Value` itself (identity). Used by the
/// `register_typed{N}` helpers to destructure args.
pub trait FromValue: Sized {
    fn from_value(v: &Value, at: Span) -> Result<Self>;
}

impl FromValue for Value {
    fn from_value(v: &Value, _at: Span) -> Result<Self> {
        Ok(v.clone())
    }
}

impl FromValue for i64 {
    fn from_value(v: &Value, at: Span) -> Result<Self> {
        match v {
            Value::Int(n) => Ok(*n),
            other => Err(EvalError::type_mismatch("integer", other.type_name(), at)),
        }
    }
}

impl FromValue for f64 {
    fn from_value(v: &Value, at: Span) -> Result<Self> {
        match v {
            Value::Int(n) => Ok(*n as f64),
            Value::Float(n) => Ok(*n),
            other => Err(EvalError::type_mismatch("number", other.type_name(), at)),
        }
    }
}

impl FromValue for bool {
    fn from_value(v: &Value, at: Span) -> Result<Self> {
        match v {
            Value::Bool(b) => Ok(*b),
            other => Err(EvalError::type_mismatch("bool", other.type_name(), at)),
        }
    }
}

impl FromValue for String {
    fn from_value(v: &Value, at: Span) -> Result<Self> {
        <Arc<str> as FromValue>::from_value(v, at).map(|s| s.to_string())
    }
}

impl FromValue for Arc<str> {
    fn from_value(v: &Value, at: Span) -> Result<Self> {
        match v {
            Value::Str(s) => Ok(s.clone()),
            Value::Symbol(s) => Ok(s.clone()),
            Value::Keyword(s) => Ok(s.clone()),
            other => Err(EvalError::type_mismatch(
                "string/symbol",
                other.type_name(),
                at,
            )),
        }
    }
}

macro_rules! from_value_narrowed_int {
    ($($t:ty => $expected:literal),* $(,)?) => {$(
        impl FromValue for $t {
            fn from_value(v: &Value, at: Span) -> Result<Self> {
                match v {
                    Value::Int(n) => <$t>::try_from(*n)
                        .map_err(|_| EvalError::type_mismatch($expected, "an integer out of range", at)),
                    other => Err(EvalError::type_mismatch($expected, other.type_name(), at)),
                }
            }
        }
    )*};
}

from_value_narrowed_int! {
    u64 => "non-negative integer",
    usize => "non-negative integer",
    u32 => "non-negative integer",
    u16 => "non-negative integer",
    u8 => "non-negative integer",
    i32 => "32-bit integer",
    i16 => "16-bit integer",
    i8 => "8-bit integer",
}

impl<T: FromValue> FromValue for Vec<T> {
    fn from_value(v: &Value, at: Span) -> Result<Self> {
        match v {
            Value::Nil => Ok(Vec::new()),
            Value::List(xs) => xs.iter().map(|x| T::from_value(x, at)).collect(),
            other => Err(EvalError::type_mismatch("list", other.type_name(), at)),
        }
    }
}

impl<T: FromValue> FromValue for Option<T> {
    fn from_value(v: &Value, at: Span) -> Result<Self> {
        match v {
            Value::Nil => Ok(None),
            other => T::from_value(other, at).map(Some),
        }
    }
}

/// Convert a Rust value into a `Value` for Lisp. Implemented for the
/// primitive types. The blanket `From<T> for Value` impls cover most
/// cases; this trait is the named interface used by typed-helper
/// registration.
pub trait IntoValue {
    fn into_value(self) -> Value;
}

impl IntoValue for Value {
    fn into_value(self) -> Value {
        self
    }
}

impl IntoValue for () {
    fn into_value(self) -> Value {
        Value::Nil
    }
}

impl IntoValue for bool {
    fn into_value(self) -> Value {
        Value::Bool(self)
    }
}

impl IntoValue for i64 {
    fn into_value(self) -> Value {
        Value::Int(self)
    }
}

macro_rules! into_value_widened_int {
    ($($t:ty),* $(,)?) => {$(
        impl IntoValue for $t {
            fn into_value(self) -> Value {
                Value::Int(i64::from(self))
            }
        }
    )*};
}

into_value_widened_int!(u32, u16, u8, i32, i16, i8);

impl IntoValue for f64 {
    fn into_value(self) -> Value {
        Value::Float(self)
    }
}

impl IntoValue for String {
    fn into_value(self) -> Value {
        Value::Str(Arc::from(self))
    }
}

impl IntoValue for &str {
    fn into_value(self) -> Value {
        Value::Str(Arc::from(self))
    }
}

impl IntoValue for Arc<str> {
    fn into_value(self) -> Value {
        Value::Str(self)
    }
}

impl<T: IntoValue> IntoValue for Option<T> {
    fn into_value(self) -> Value {
        match self {
            None => Value::Nil,
            Some(x) => x.into_value(),
        }
    }
}

impl<T: IntoValue> IntoValue for Vec<T> {
    fn into_value(self) -> Value {
        Value::list(self.into_iter().map(IntoValue::into_value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arity_check() {
        assert!(Arity::Exact(2).check(2).is_ok());
        assert!(Arity::Exact(2).check(3).is_err());
        assert!(Arity::AtLeast(1).check(5).is_ok());
        assert!(Arity::AtLeast(1).check(0).is_err());
        assert!(Arity::Range(1, 3).check(2).is_ok());
        assert!(Arity::Range(1, 3).check(4).is_err());
        assert!(Arity::Any.check(0).is_ok());
        assert!(Arity::Any.check(1000).is_ok());
    }

    #[test]
    fn from_value_round_trips_primitives() {
        let sp = Span::synthetic();
        assert_eq!(i64::from_value(&Value::Int(42), sp).unwrap(), 42);
        assert_eq!(f64::from_value(&Value::Float(1.5), sp).unwrap(), 1.5);
        assert!(bool::from_value(&Value::Bool(true), sp).unwrap());
        assert_eq!(
            String::from_value(&Value::Str(Arc::from("hi")), sp).unwrap(),
            "hi"
        );
    }

    #[test]
    fn from_value_int_to_float_coerces() {
        let sp = Span::synthetic();
        assert_eq!(f64::from_value(&Value::Int(3), sp).unwrap(), 3.0);
    }

    #[test]
    fn from_value_option_nil_is_none() {
        let sp = Span::synthetic();
        assert_eq!(
            <Option<i64> as FromValue>::from_value(&Value::Nil, sp).unwrap(),
            None
        );
        assert_eq!(
            <Option<i64> as FromValue>::from_value(&Value::Int(7), sp).unwrap(),
            Some(7)
        );
    }

    #[test]
    fn narrowed_ints_refuse_out_of_range() {
        let sp = Span::synthetic();
        assert_eq!(u64::from_value(&Value::Int(7), sp).unwrap(), 7);
        assert!(u64::from_value(&Value::Int(-1), sp).is_err());
        assert!(u8::from_value(&Value::Int(256), sp).is_err());
        assert!(i32::from_value(&Value::Str(Arc::from("7")), sp).is_err());
        assert!(matches!(7u8.into_value(), Value::Int(7)));
    }

    #[test]
    fn string_reads_what_arc_str_reads() {
        let sp = Span::synthetic();
        for v in [
            Value::Str(Arc::from("warn")),
            Value::Keyword(Arc::from("warn")),
            Value::Symbol(Arc::from("warn")),
        ] {
            assert_eq!(String::from_value(&v, sp).unwrap(), "warn");
            assert_eq!(&*<Arc<str>>::from_value(&v, sp).unwrap(), "warn");
        }
        assert!(String::from_value(&Value::Int(1), sp).is_err());
    }

    #[test]
    fn vec_converts_each_element() {
        let sp = Span::synthetic();
        let xs = Value::list([Value::Int(1), Value::Int(2)]);
        assert_eq!(Vec::<i64>::from_value(&xs, sp).unwrap(), vec![1, 2]);
        assert_eq!(Vec::<Value>::from_value(&xs, sp).unwrap().len(), 2);
        let mixed = Value::list([Value::Int(1), Value::Str(Arc::from("x"))]);
        assert!(Vec::<i64>::from_value(&mixed, sp).is_err());
    }

    #[test]
    fn from_value_type_mismatch_reports_expected_kind() {
        let sp = Span::synthetic();
        let err = i64::from_value(&Value::Str(Arc::from("x")), sp).unwrap_err();
        assert!(matches!(
            err,
            EvalError::TypeMismatch {
                expected: "integer",
                ..
            }
        ));
    }

    #[test]
    fn into_value_round_trips() {
        assert!(matches!(42i64.into_value(), Value::Int(42)));
        assert!(matches!(true.into_value(), Value::Bool(true)));
        assert!(matches!(().into_value(), Value::Nil));
        match String::from("hello").into_value() {
            Value::Str(s) => assert_eq!(&*s, "hello"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn into_value_vec_produces_list() {
        let v: Vec<i64> = vec![1, 2, 3];
        match v.into_value() {
            Value::List(xs) => {
                assert_eq!(xs.len(), 3);
                assert!(matches!(&xs[0], Value::Int(1)));
            }
            other => panic!("{other:?}"),
        }
    }
}
