//! VM run loop — interprets a `Chunk` against the host's
//! `Interpreter<H>` (for native-fn dispatch + global env access).
//!
//! The VM is a thin wrapper: stack of `Value`s + stack of `Frame`s +
//! IP. Native fns and closures both go through `Interpreter::apply`
//! semantics — same `FnRegistry`, same `Env`, same Value type as the
//! tree-walker. This means primitives written for the eval crate
//! (arithmetic, list, hash-map, channel, ...) just work.

use std::sync::{Arc, Mutex};

use tatara_lisp::Span;
use thiserror::Error;

use super::chunk::{CaptureSource, Chunk, CompiledFn, FnRef};
use super::fuse::Num;
use super::op::{Arith, Op};
use crate::env::Env;
use crate::error::EvalError;
use crate::eval::Interpreter;
use crate::ffi::FnRegistry;
use crate::value::Value;

mod fused;
mod park;

pub(crate) trait Reach<H: 'static> {
    const BLOCKS: bool;
    const HANDS_OVER: bool;
    fn registry(&self) -> &FnRegistry<H>;
    fn globals(&self) -> &Env;
    fn may_park(&self, callee: &Value) -> bool;
    fn apply(
        &mut self,
        callee: &Value,
        args: Vec<Value>,
        host: &mut H,
        at: Span,
    ) -> Result<Value, EvalError>;
    fn eval_sexp(&mut self, form: &tatara_lisp::Spanned, host: &mut H) -> Result<Value, EvalError>;
}

type Lifted = Option<(Arc<Chunk>, usize)>;

const LIFTS_KEPT: usize = 4096;

thread_local! {
    static LIFTED: std::cell::RefCell<
        crate::fasthash::FastMap<usize, (std::sync::Weak<crate::value::Closure>, Lifted)>,
    > = std::cell::RefCell::default();
}

/// A tree-walker closure as VM code that runs in the closure's own
/// environment, or `None` when its body holds a form only the tree-walker
/// runs. The code is made once for each closure.
pub(crate) fn compiled(c: &Arc<crate::value::Closure>) -> Option<CompiledClosure> {
    let key = Arc::as_ptr(c) as usize;
    let kept = LIFTED.with(|all| all.borrow().get(&key).map(|(_, lifted)| lifted.clone()));
    let lifted = kept.unwrap_or_else(|| {
        let lifted = code_of(c);
        LIFTED.with(|all| {
            let mut all = all.borrow_mut();
            if all.len() >= LIFTS_KEPT {
                all.retain(|_, (of, _)| of.strong_count() > 0);
            }
            if all.len() >= LIFTS_KEPT {
                all.clear();
            }
            all.insert(key, (Arc::downgrade(c), lifted.clone()));
        });
        lifted
    });
    let (chunk, fn_index) = lifted?;
    Some(CompiledClosure {
        body: Arc::clone(&chunk.fn_table[fn_index]),
        captures: Vec::new(),
        chunk,
        globals: c.captured_env.clone(),
        fn_index,
    })
}

fn code_of(c: &crate::value::Closure) -> Lifted {
    use tatara_lisp::{Atom, Spanned, SpannedForm};
    let word = |name: &str| Spanned::new(c.source, SpannedForm::Atom(Atom::Symbol(name.into())));
    let mut params: Vec<Spanned> = c.params.iter().map(|p| word(p)).collect();
    if let Some(rest) = &c.rest {
        params.extend([word("&rest"), word(rest)]);
    }
    let mut form = vec![
        word("lambda"),
        Spanned::new(c.source, SpannedForm::List(params)),
    ];
    form.extend(c.body.iter().cloned());
    let mut chunk =
        super::compile::compile_program(&[Spanned::new(c.source, SpannedForm::List(form))]).ok()?;
    let fn_index = chunk.fn_table.len().checked_sub(1)?;
    Arc::get_mut(&mut chunk.fn_table[fn_index])?.name = c.name.clone();
    let walks = chunk
        .fn_table
        .iter()
        .any(|f| f.ops.iter().any(|op| matches!(op, Op::EvalSexp(_))));
    (!walks).then(|| (Arc::new(chunk), fn_index))
}

#[derive(Debug)]
struct Handed(Value);

pub(crate) fn hand_over(v: Value) -> Value {
    Value::Foreign(Arc::new(Handed(v)))
}

pub(crate) fn handed(v: &Value) -> Option<Value> {
    match v {
        Value::Foreign(any) => any.downcast_ref::<Handed>().map(|h| h.0.clone()),
        _ => None,
    }
}

impl<H: 'static> Reach<H> for Interpreter<H> {
    const BLOCKS: bool = true;
    const HANDS_OVER: bool = false;
    fn registry(&self) -> &FnRegistry<H> {
        &self.registry
    }
    fn globals(&self) -> &Env {
        self.globals_snapshot()
    }
    fn may_park(&self, callee: &Value) -> bool {
        self.callee_may_park(callee)
    }
    fn apply(
        &mut self,
        callee: &Value,
        args: Vec<Value>,
        host: &mut H,
        at: Span,
    ) -> Result<Value, EvalError> {
        self.apply_external_value(callee, args, host, at)
    }
    fn eval_sexp(&mut self, form: &tatara_lisp::Spanned, host: &mut H) -> Result<Value, EvalError> {
        self.eval_spanned(form, host)
    }
}

struct Callback<'a, H, const HANDS_OVER: bool> {
    registry: &'a FnRegistry<H>,
    expander: &'a tatara_lisp::SpannedExpander,
    globals: &'a Env,
}

impl<H: 'static, const HANDS_OVER: bool> Reach<H> for Callback<'_, H, HANDS_OVER> {
    const BLOCKS: bool = false;
    const HANDS_OVER: bool = HANDS_OVER;
    fn registry(&self) -> &FnRegistry<H> {
        self.registry
    }
    fn globals(&self) -> &Env {
        self.globals
    }
    fn may_park(&self, _: &Value) -> bool {
        false
    }
    fn apply(
        &mut self,
        callee: &Value,
        args: Vec<Value>,
        host: &mut H,
        at: Span,
    ) -> Result<Value, EvalError> {
        crate::eval::apply_external(callee, args, at, self.registry, self.expander, host)
    }
    fn eval_sexp(&mut self, form: &tatara_lisp::Spanned, host: &mut H) -> Result<Value, EvalError> {
        let mut env = self.globals.clone();
        let expanded =
            crate::eval::fully_expand_with(form, self.registry, self.expander, &env, host)?;
        crate::eval::eval_in(&mut env, self.registry, self.expander, &expanded, host)
    }
}

pub use park::{
    FindHandle, NameHandle, ParkError, Parked, ParkedFrame, ParkedHandler, ParkedValue,
};

#[derive(Debug, Error)]
pub enum VmError {
    #[error("stack underflow at op {ip}")]
    Underflow { ip: usize },
    #[error("unbound symbol `{name}` at {at}")]
    Unbound { name: String, at: Span },
    #[error("not callable: {kind} at {at}")]
    NotCallable { kind: &'static str, at: Span },
    #[error("arity mismatch: expected {expected}, got {got} at {at}")]
    Arity {
        expected: usize,
        got: usize,
        rest: bool,
        at: Span,
    },
    #[error("eval error: {0}")]
    Eval(#[from] crate::error::EvalError),
    #[error("local index out of bounds: {0}")]
    BadLocal(usize),
    /// The execution budget ran out.
    ///
    /// **This is the variant that makes failure BOUNDED AND CATCHABLE**, and
    /// it is the prerequisite for supervision: a supervisor has nothing to
    /// restart if a runaway computation aborts the OS process instead of
    /// returning.
    ///
    /// Measured before this existed: deep non-tail recursion on the
    /// tree-walker SIGABRTs at 4-5k frames, and a `try`/`catch` wrapped
    /// directly around it does NOT intercept — while the same `try`/`catch`
    /// demonstrably catches a division by zero. The tree-walker's recursion
    /// IS the Rust call stack, so a counter cannot see it. The VM's frame
    /// stack is a heap `Vec`, which is why the bound is achievable here and
    /// only here.
    ///
    /// A `try` sees it as the tree-walker's `EvalError::BudgetExceeded` would
    /// be seen — tag `depth-exceeded` or `fuel-exhausted` — so the two
    /// executors agree on what a program can catch. Depth unwinds the frames
    /// it counted, so its handler runs; fuel stays spent, so its handler's
    /// first instruction refuses again and the error leaves the `try`. Only
    /// an uncaught one reaches the embedder, still as this variant, which is
    /// what a supervisor classifies as a runaway.
    #[error("execution budget exhausted: {what} (limit {limit})")]
    BudgetExhausted {
        what: &'static str,
        limit: usize,
        dimension: crate::error::BudgetDimension,
        /// The innermost named function running when it fired.
        function: Option<Arc<str>>,
        at: Span,
    },
    /// A primitive parked, but this run has no scheduler — so nothing will
    /// ever deliver what it is waiting for.
    ///
    /// [`Vm::run`] drives to completion with no concurrent processes, so a
    /// park inside it is not "wait a moment", it is *wait forever*. Naming
    /// it a deadlock rather than silently spinning or silently returning nil
    /// is the difference between a diagnosable hang and an inexplicable one.
    #[error("deadlock: a primitive parked, but `run` has no scheduler to unblock it — use `step`/`resume`")]
    Deadlocked,
    /// A callee that cannot park, parked.
    ///
    /// The VM keeps a copy of a call's arguments for every callee **except**
    /// one registered through `register_owned_fn`, because that copy is what
    /// stops an owned primitive from ever seeing an unaliased argument (see
    /// `Interpreter::callee_may_park`). An owned primitive receives its
    /// arguments by value, so it has consumed them before its first line runs
    /// and [`Park`]'s "must have consumed nothing" contract is unsatisfiable
    /// there by construction. One that calls [`Vm::park`] anyway has broken a
    /// contract nothing else can rescue: the arguments are gone and the retry
    /// would re-execute against a truncated operand stack.
    ///
    /// Naming it is the point. The alternative — keeping the copy
    /// unconditionally "to be safe" — is what made the whole in-place class
    /// unreachable, and silently retrying on a wrong stack is worse than
    /// either.
    #[error("park contract: a {kind} that cannot park returned the park sentinel at {at} — parking primitives must be registered with `register_awaitable_fn`")]
    ParkContract { kind: &'static str, at: Span },
}

/// An execution budget: how much work one run may do before it is stopped.
///
/// Two independent dimensions, because **fuel bounds TIME and depth bounds
/// SPACE** and neither implies the other. A tight non-recursive loop
/// exhausts fuel without growing the frame stack; a deep recursion grows
/// the frame stack while executing few instructions per frame.
///
/// The default is deliberately generous — this is a runaway guard, not a
/// quota. A program that legitimately needs more says so.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    /// Instructions this run may execute. `None` for unbounded.
    pub fuel: Option<usize>,
    /// Maximum simultaneous call frames. `None` for unbounded.
    pub max_depth: Option<usize>,
    /// Instructions per scheduling slice before the VM yields.
    ///
    /// `None` — the default — means run to completion, so every existing
    /// caller is bit-identical. A scheduler sets this to get **preemption
    /// with no yield points in user code**, which is the property BEAM has
    /// and cooperative async does not: a tight arithmetic loop cannot starve
    /// its siblings, because the reduction counter does not ask its
    /// permission.
    ///
    /// This is the same counter as `fuel`. Bounded failure and preemption
    /// are one mechanism read two ways — one is a ceiling on total work, the
    /// other a ceiling per slice.
    pub quantum: Option<usize>,
}

/// What a step of execution produced.
#[derive(Clone, Debug)]
pub enum Progress {
    /// The program finished.
    Done(Value),
    /// The quantum expired with the frame stack intact. Call
    /// [`Vm::resume`] to continue exactly where it stopped.
    ///
    /// This is possible **only** because the VM's frame stack is a heap
    /// `Vec`. A tree-walker's continuation lives on the host stack and
    /// cannot be parked, which is why §V.8 records preemption and host
    /// re-entry as mutually exclusive.
    Yielded,
    /// A primitive could not complete and asked to be retried later — an
    /// empty mailbox, an unready channel. The frame stack is intact and
    /// **the instruction pointer has been rewound to the call**, so
    /// [`Vm::resume`] re-executes it.
    ///
    /// This is the difference between a scheduler that can block a process
    /// and one that can only busy-wait. A busy-wait is not merely wasteful:
    /// it burns the process's fuel, so a process waiting on a message it
    /// will eventually receive can die of a budget it never needed.
    Blocked,
}

/// Returned by a primitive that cannot complete yet.
///
/// ## The contract, which the VM cannot check for you
///
/// A primitive that parks **must have consumed nothing**. The VM restores
/// the operand stack and rewinds the instruction pointer, so the call runs
/// again from the top — meaning a park is only correct if the primitive is
/// *idempotent up to the point it parks*. Dequeue-then-park loses the
/// message; check-then-park does not.
///
/// [`Vm::park`] is the constructor; [`Vm::is_park`] the test.
#[derive(Debug)]
pub struct Park;

/// The call-depth bound both executors default to.
///
/// One constant for the VM's frame stack and the tree-walker's nested calls,
/// so the two tiers refuse the same recursion at the same depth. The
/// tree-walker can hold it because it grows its host stack on demand (see
/// `eval::call_closure`) rather than overflowing the thread's fixed one.
pub const DEFAULT_MAX_DEPTH: usize = 100_000;

/// The fuel [`Budget::default`] allows: a runaway guard, not a quota.
pub const DEFAULT_FUEL: usize = 50_000_000;

impl Default for Budget {
    fn default() -> Self {
        Self {
            fuel: Some(DEFAULT_FUEL),
            max_depth: Some(DEFAULT_MAX_DEPTH),
            quantum: None,
        }
    }
}

impl Budget {
    /// What an [`crate::Interpreter`] runs under until its host says
    /// otherwise: depth bounded at [`DEFAULT_MAX_DEPTH`], fuel unbounded.
    ///
    /// Fuel is unbounded here, unlike [`Budget::default`], because the
    /// tree-walker's callers include long-lived embedders — a REPL, a daemon's
    /// rule engine, a simulation measured in minutes — for which no
    /// program-independent step count is honest. The VM's default is a
    /// supervision quantum; this is a runaway guard on space only, and a host
    /// that wants time bounded too says how much.
    #[must_use]
    pub const fn tree_walker_default() -> Self {
        Self {
            fuel: None,
            max_depth: Some(DEFAULT_MAX_DEPTH),
            quantum: None,
        }
    }

    /// No limits. For a caller that has its own supervision.
    pub fn unbounded() -> Self {
        Self {
            fuel: None,
            max_depth: None,
            quantum: None,
        }
    }

    /// A budget that yields every `reductions` instructions. What a
    /// scheduler uses.
    pub fn preemptive(reductions: usize) -> Self {
        Self {
            quantum: Some(reductions),
            ..Self::default()
        }
    }

    /// A small budget, for a caller that wants a fast typed failure —
    /// a macro expansion, or an untrusted computation.
    pub fn small() -> Self {
        Self {
            fuel: Some(1_000_000),
            max_depth: Some(1_000),
            quantum: None,
        }
    }
}

/// One installed exception handler. Pushed by `PushHandler`, popped
/// by `PopHandler` or activated when an error unwinds through this
/// frame.
#[derive(Debug, Clone, Copy)]
struct HandlerRecord {
    /// IP to jump to on error.
    catch_ip: usize,
    /// Local slot to store the error Value into before resuming.
    error_local: usize,
    /// Stack length AT push time — on error, the runtime truncates
    /// any stale temporaries left over from a partially-evaluated
    /// body so handler logic starts on a clean slate.
    stack_at_push: usize,
}

/// One activation record. The VM is a stack of these.
type Cells = crate::fasthash::FastMap<usize, Arc<Mutex<Value>>>;

struct Frame {
    /// The closure being run: its body, its captured cells, and the chunk it
    /// was compiled into, whose constants, global names and nested functions
    /// the body's operands index. Not the chunk the run started from: a closure
    /// made by an earlier program (a REPL line, a definition swapped in at run
    /// time) is called from a later one. The program's top level is a closure
    /// that captured nothing. `None` only while the frame is being dropped.
    cc: Code,
    func_ref: FnRef,
    /// IP within the body's ops.
    ip: usize,
    /// First local-slot index in the shared value stack — locals
    /// live at `stack[locals_base..locals_base + func.locals]`.
    locals_base: usize,
    /// First slot ABOVE the locals — temporaries push here.
    /// (Equal to `locals_base + func.locals` at frame entry, never moves.)
    stack_base: usize,
    /// What most frames never have, so that a call writes one cache line.
    rare: Option<Box<Rare>>,
    ended: u64,
}

/// The code a frame runs. A function that calls itself runs the closure a frame
/// below it holds already, and names that frame: a count less for every call.
/// The frame named is below, so it is there as long as this one is, and only
/// the frame on top is ever given other code.
enum Code {
    Own(Arc<CompiledClosure>),
    Same(usize),
    Gone,
}

fn code(frames: &[Frame], at: usize) -> &Arc<CompiledClosure> {
    let held = match &frames[at].cc {
        Code::Same(below) => &frames[*below].cc,
        own => own,
    };
    match held {
        Code::Own(cc) => cc,
        _ => unreachable!("a frame that runs holds its code"),
    }
}

#[derive(Default)]
struct Rare {
    /// Where this frame finds the names it does not hold, when that is not the
    /// program's globals: a closure the tree-walker made, run on the VM.
    scope: Option<Env>,
    /// Heap-promoted cells for THIS frame's locals that have been
    /// captured by inner closures. Keyed by local slot index;
    /// established lazily on first `MakeClosure` that references the
    /// slot. After promotion, `set!`/`StoreLocal` writes through the
    /// cell so every closure capturing the slot sees the change.
    cells: Cells,
    /// Active error handlers on this frame, innermost last.
    handlers: Vec<HandlerRecord>,
}

impl Rare {
    fn of(scope: Option<Env>, cells: Cells, handlers: Vec<HandlerRecord>) -> Option<Box<Self>> {
        (scope.is_some() || !cells.is_empty() || !handlers.is_empty()).then(|| {
            Box::new(Self {
                scope,
                cells,
                handlers,
            })
        })
    }
}

impl Frame {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn of(cc: Arc<CompiledClosure>, locals_base: usize) -> Self {
        Self {
            func_ref: FnRef::Table(cc.fn_index),
            stack_base: locals_base + cc.body.locals,
            cc: Code::Own(cc),
            ip: 0,
            locals_base,
            rare: None,
            ended: crate::closed::mark(),
        }
    }

    fn top(chunk: &Arc<Chunk>, globals: &Env) -> Self {
        let whole = CompiledClosure {
            body: Arc::clone(&chunk.top),
            captures: Vec::new(),
            chunk: Arc::clone(chunk),
            globals: globals.clone(),
            fn_index: 0,
        };
        let mut frame = Self::of(Arc::new(whole), 0);
        frame.func_ref = FnRef::Top;
        frame
    }

    #[inline]
    fn scope(&self) -> Option<&Env> {
        self.rare.as_ref()?.scope.as_ref()
    }

    #[inline]
    fn cell(&self, slot: usize) -> Option<&Arc<Mutex<Value>>> {
        self.rare.as_ref()?.cells.get(&slot)
    }

    fn rare(&mut self) -> &mut Rare {
        self.rare.get_or_insert_default()
    }

    /// Whether every local is on the stack and every other name a global.
    #[inline]
    fn plain(&self) -> bool {
        self.rare
            .as_ref()
            .is_none_or(|rare| rare.scope.is_none() && rare.cells.is_empty())
    }

    /// Let go of what belongs to the activation that ends.
    fn end_cells(&mut self) {
        if let Some(rare) = self.rare.take() {
            crate::closed::end_slots(rare.cells.values());
        }
    }
}

/// A frame that goes takes its cells with it. A cell a closure captured is
/// shared with that closure, and a `letrec` stores the closure in the cell it
/// captures, so the two would hold each other after the frame is gone.
impl Drop for Frame {
    fn drop(&mut self) {
        self.end_cells();
        self.cc = Code::Gone;
        crate::closed::settle(self.ended);
    }
}

/// The VM. Owns the stack + frame stack while a program runs.
pub struct Vm {
    stack: Vec<Value>,
    frames: Vec<Frame>,
    budget: Budget,
    /// Instructions executed so far in this run.
    burned: usize,
    /// Instructions executed in the current scheduling slice.
    slice: usize,
    /// Set once the top frame is installed, so `resume` can tell a parked
    /// VM from an unstarted one.
    started: bool,
    /// Set by `do_call` when a primitive parked. Read and cleared by the
    /// run loop, which turns it into [`Progress::Blocked`].
    blocked: bool,
    handed: Option<Value>,
    scoped: bool,
    links: fused::Links,
    globals: crate::fasthash::FastMap<(usize, usize), CachedGlobal>,
    entry: Option<(Arc<CompiledFn>, bool)>,
}

struct CachedGlobal {
    stamp: crate::env::EnvStamp,
    value: Value,
    _pin: std::sync::Weak<Chunk>,
}

impl Vm {
    /// The value a primitive returns to park the calling process.
    ///
    /// See [`Park`] for the contract: the primitive must not have consumed
    /// anything, because the call will run again.
    pub fn park() -> Value {
        Value::Foreign(std::sync::Arc::new(Park))
    }

    /// Is this the park sentinel?
    pub fn is_park(v: &Value) -> bool {
        matches!(v, Value::Foreign(any) if any.is::<Park>())
    }

    pub fn new() -> Self {
        Self {
            stack: Vec::with_capacity(256),
            frames: Vec::with_capacity(64),
            ..Self::bare()
        }
    }

    pub(crate) fn for_callbacks() -> Self {
        #[cfg(test)]
        CALLBACK_VMS.with(|n| n.set(n.get() + 1));
        Self::bare()
    }

    pub(crate) fn for_coroutine() -> Self {
        Self {
            scoped: true,
            ..Self::bare()
        }
    }

    fn bare() -> Self {
        Self {
            stack: Vec::new(),
            frames: Vec::new(),
            budget: Budget::default(),
            burned: 0,
            slice: 0,
            started: false,
            blocked: false,
            handed: None,
            scoped: false,
            links: fused::Links::default(),
            globals: crate::fasthash::FastMap::default(),
            entry: None,
        }
    }

    /// Run under an explicit budget.
    pub fn with_budget(budget: Budget) -> Self {
        Self {
            budget,
            ..Self::new()
        }
    }

    /// Instructions executed since the last reset. Exposed so a caller can
    /// report cost rather than infer it.
    pub fn burned(&self) -> usize {
        self.burned
    }

    /// Charge one instruction and check both dimensions.
    ///
    /// Inlined and branch-predictable: a decrement plus two
    /// already-predicted comparisons. Measured context — the shipped
    /// tree-walker runs ~740 ns per loop iteration, roughly 250-300 cycles
    /// per elementary operation, so this check is well under 1 % there. It
    /// is proportionally more visible in the VM and still far cheaper than
    /// the `Op` clone it sits beside.
    ///
    /// Returns `false` when the scheduling slice is spent and the VM should
    /// park. That is the whole preemption mechanism: one counter, read as a
    /// total ceiling (`fuel`) and as a per-slice ceiling (`quantum`).
    /// A budget refusal at the instruction about to run, naming the
    /// innermost named function — the one the tree-walker names too.
    #[cold]
    fn exhausted(
        &self,
        what: &'static str,
        dimension: crate::error::BudgetDimension,
        limit: usize,
    ) -> VmError {
        let bodies = || {
            (0..self.frames.len())
                .rev()
                .map(|at| &code(&self.frames, at).body)
        };
        let at = bodies()
            .zip(self.frames.last())
            .find_map(|(body, f)| body.spans.get(f.ip).copied())
            .unwrap_or_else(Span::synthetic);
        let function = bodies().find_map(|body| body.name.clone());
        VmError::BudgetExhausted {
            what,
            limit,
            dimension,
            function,
            at,
        }
    }

    #[inline]
    fn charge(&mut self) -> Result<bool, VmError> {
        self.burned += 1;
        self.slice += 1;
        if let Some(limit) = self.budget.fuel {
            if self.burned > limit {
                return Err(self.exhausted(
                    "fuel (instructions executed)",
                    crate::error::BudgetDimension::Fuel,
                    limit,
                ));
            }
        }
        if let Some(limit) = self.budget.max_depth {
            if self.frames.len() > limit {
                return Err(self.exhausted(
                    "call depth",
                    crate::error::BudgetDimension::Depth,
                    limit,
                ));
            }
        }
        if let Some(q) = self.budget.quantum {
            // **A slice must always execute at least one instruction.** This
            // is the scheduler's progress guarantee, and it is arithmetic
            // rather than obvious, so it is spelled out:
            //
            // `charge` runs at the top of the loop, BEFORE the instruction it
            // accounts for — `slice` therefore counts the instruction *about
            // to* run, not one already run. Parking at `slice >= q` executed
            // `q - 1` instructions per slice, which at `q == 1` is none:
            // charge, park, resume, charge, park, forever, with the process
            // permanently `Runnable` and the trace empty. Measured — three
            // processes, 500 rounds, zero instructions.
            //
            // `>` accounts for the ordering, and `max(1)` closes the same hole
            // at `q == 0`, so progress holds for every value the field can
            // hold rather than for the ones anyone happened to try.
            if self.slice > q.max(1) {
                self.slice = 0;
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Execute a chunk against the host interpreter. Returns the
    /// final value (the program's result). Errors that escape an
    /// active `(try ...)` handler propagate to the caller.
    ///
    /// Convenience wrapper for callers holding a `&Chunk` — clones into
    /// an `Arc<Chunk>`. Prefer `run_arc` when the chunk is already
    /// `Arc`-shared (e.g. from the host interpreter's compile cache).
    pub fn run<H: 'static>(
        &mut self,
        chunk: &Chunk,
        interp: &mut Interpreter<H>,
        host: &mut H,
    ) -> Result<Value, VmError> {
        let chunk_arc = Arc::new(chunk.clone());
        self.run_arc(chunk_arc, interp, host)
    }

    /// Like `run`, but takes ownership of an `Arc<Chunk>` so closures
    /// produced via `MakeClosure` can carry a cheap clone of the chunk
    /// for self-contained re-invocation through `Caller::apply_value`.
    pub fn run_arc<H: 'static>(
        &mut self,
        chunk: Arc<Chunk>,
        interp: &mut Interpreter<H>,
        host: &mut H,
    ) -> Result<Value, VmError> {
        // Reset state.
        self.stack.clear();
        self.frames.clear();
        // Allocate the top-level frame.
        let top_locals = chunk.top.locals;
        let top_frame = Frame::top(&chunk, interp.globals_snapshot());
        // Reserve slots for locals.
        for _ in 0..top_locals {
            self.stack.push(Value::Nil);
        }
        self.frames.push(top_frame);
        self.started = true;
        self.slice = 0;

        // Drive to completion. A quantum-parked VM is resumed here, so every
        // pre-existing caller sees exactly the old behaviour whether or not a
        // quantum is set — only a scheduler calling `step`/`resume` observes
        // the park.
        loop {
            match self.run_with_handlers(&chunk, interp, host)? {
                Progress::Done(v) => return Ok(v),
                Progress::Yielded => continue,
                // `run` is the no-scheduler path; see VmError::Deadlocked.
                Progress::Blocked => return Err(VmError::Deadlocked),
            }
        }
    }

    /// Start a program and run it for at most one quantum.
    ///
    /// Returns [`Progress::Yielded`] with the frame stack intact when the
    /// slice expires. This plus [`Vm::resume`] is the whole scheduler
    /// interface.
    pub fn step<H: 'static>(
        &mut self,
        chunk: Arc<Chunk>,
        interp: &mut Interpreter<H>,
        host: &mut H,
    ) -> Result<Progress, VmError> {
        if !self.started {
            self.stack.clear();
            self.frames.clear();
            let top_locals = chunk.top.locals;
            self.frames
                .push(Frame::top(&chunk, interp.globals_snapshot()));
            for _ in 0..top_locals {
                self.stack.push(Value::Nil);
            }
            self.started = true;
        }
        self.slice = 0;
        self.run_with_handlers(&chunk, interp, host)
    }

    /// Continue a parked VM for another quantum.
    pub fn resume<H: 'static>(
        &mut self,
        chunk: Arc<Chunk>,
        interp: &mut Interpreter<H>,
        host: &mut H,
    ) -> Result<Progress, VmError> {
        self.step(chunk, interp, host)
    }

    /// Has this VM been started (and therefore may hold parked state)?
    pub fn is_started(&self) -> bool {
        self.started
    }

    /// Inner main interpret loop — runs until Halt, Return at top,
    /// or an error. Errors are caught by `run_with_handlers` which
    /// routes them through any installed `(try ...)` handlers.
    /// `chunk` is `&Arc<Chunk>` (not `&Chunk`) so `Op::MakeClosure` can
    /// stash a cheap `Arc::clone` into the produced `CompiledClosure`.
    fn run_inner<H: 'static, R: Reach<H>>(
        &mut self,
        chunk: &Arc<Chunk>,
        interp: &mut R,
        host: &mut H,
    ) -> Result<Progress, VmError> {
        let fused = interp.registry().fused;
        loop {
            if fused {
                self.run_fused(interp);
            }
            if !self.charge()? {
                return Ok(Progress::Yielded);
            }
            // Snapshot the current frame fields to avoid simultaneous
            // borrows. We index by `frames.last()` cheaply.
            let frame_idx = self.frames.len() - 1;
            let (op, span);
            {
                let f = &self.frames[frame_idx];
                let body = &code(&self.frames, frame_idx).body;
                if f.ip >= body.ops.len() {
                    // Implicit Halt — should never happen with a
                    // well-compiled chunk; defensive abort.
                    return Ok(Progress::Done(self.pop_or_nil()));
                }
                op = body.ops[f.ip];
                span = body.spans.get(f.ip).copied().unwrap_or(Span::synthetic());
            }
            self.frames[frame_idx].ip += 1;

            match op {
                Op::Halt => {
                    return Ok(Progress::Done(self.pop_or_nil()));
                }
                Op::Nil => self.stack.push(Value::Nil),
                Op::True => self.stack.push(Value::Bool(true)),
                Op::False => self.stack.push(Value::Bool(false)),
                Op::Int(n) => self.stack.push(Value::Int(n)),
                Op::Const(idx) => {
                    let v = code(&self.frames, frame_idx).chunk.consts.get(idx).clone();
                    self.stack.push(v);
                }

                Op::Pop => {
                    self.stack.pop().ok_or(VmError::Underflow { ip: 0 })?;
                }
                Op::Dup => {
                    let v = self
                        .stack
                        .last()
                        .ok_or(VmError::Underflow { ip: 0 })?
                        .clone();
                    self.stack.push(v);
                }

                Op::LoadLocal(idx) => {
                    let f = &self.frames[frame_idx];
                    // If the slot has been promoted to a cell (because
                    // an inner closure captured it), read through the
                    // cell so we see any set! made via StoreCaptured.
                    if let Some(cell) = f.cell(idx) {
                        let v = cell.lock().unwrap().clone();
                        self.stack.push(v);
                    } else {
                        let abs = f.locals_base + idx;
                        let v = self.stack.get(abs).cloned().ok_or(VmError::BadLocal(idx))?;
                        self.stack.push(v);
                    }
                }
                Op::StoreLocal(idx) => {
                    let v = self.stack.pop().ok_or(VmError::Underflow { ip: 0 })?;
                    let f = &self.frames[frame_idx];
                    // Same dual path: write through the cell when
                    // the slot has been promoted.
                    if let Some(cell) = f.cell(idx).cloned() {
                        *cell.lock().unwrap() = v;
                    } else {
                        let abs = f.locals_base + idx;
                        if abs >= self.stack.len() {
                            return Err(VmError::BadLocal(idx));
                        }
                        self.stack[abs] = v;
                    }
                }

                Op::LoadCaptured(idx) => {
                    let cell = code(&self.frames, frame_idx)
                        .captures
                        .get(idx)
                        .cloned()
                        .ok_or(VmError::BadLocal(idx))?;
                    let v = cell.lock().unwrap().clone();
                    self.stack.push(v);
                }
                Op::StoreCaptured(idx) => {
                    let v = self.stack.pop().ok_or(VmError::Underflow { ip: 0 })?;
                    let cell = code(&self.frames, frame_idx)
                        .captures
                        .get(idx)
                        .cloned()
                        .ok_or(VmError::BadLocal(idx))?;
                    *cell.lock().unwrap() = v;
                }

                Op::LoadGlobal(name_idx) => {
                    let v = self.load_global(interp, frame_idx, name_idx, span)?;
                    self.stack.push(v);
                }
                Op::StoreGlobal(name_idx) => {
                    let name = code(&self.frames, frame_idx)
                        .chunk
                        .names
                        .get(name_idx)
                        .clone();
                    let v = self.stack.pop().ok_or(VmError::Underflow { ip: 0 })?;
                    match self.frames[frame_idx].scope() {
                        Some(scope) => crate::eval::assign(scope, &name, v, span)?,
                        None => interp.globals().define(name, v),
                    }
                }

                Op::Jmp(target) => {
                    self.frames[frame_idx].ip = target;
                }
                Op::JmpNot(target) => {
                    let v = self.stack.pop().ok_or(VmError::Underflow { ip: 0 })?;
                    if !v.is_truthy() {
                        self.frames[frame_idx].ip = target;
                    }
                }
                Op::JmpIf(target) => {
                    let v = self.stack.pop().ok_or(VmError::Underflow { ip: 0 })?;
                    if v.is_truthy() {
                        self.frames[frame_idx].ip = target;
                    }
                }

                Op::MakeClosure(fn_idx) => {
                    let body = Arc::clone(&code(&self.frames, frame_idx).chunk.fn_table[fn_idx]);
                    // Build the captures array for the new closure.
                    // For each capture descriptor: pull the cell
                    // from the appropriate slot in the CURRENT frame.
                    // Promotion: when a Local source first appears,
                    // promote the slot to a heap cell (insert into
                    // local_cells, copy the current stack value into
                    // the cell). Subsequent MakeClosures referencing
                    // the same slot reuse that same cell — so set!
                    // through any closure is observable to all
                    // closures sharing the slot.
                    let mut closure_captures: Vec<Arc<Mutex<Value>>> =
                        Vec::with_capacity(body.captures.len());
                    for (_, source) in &body.captures {
                        let cell = match source {
                            CaptureSource::Local(local_idx) => {
                                let f = &mut self.frames[frame_idx];
                                if let Some(existing) = f.cell(*local_idx).cloned() {
                                    existing
                                } else {
                                    let abs = f.locals_base + local_idx;
                                    let v = self
                                        .stack
                                        .get(abs)
                                        .cloned()
                                        .ok_or(VmError::BadLocal(*local_idx))?;
                                    let cell = Arc::new(Mutex::new(v));
                                    self.frames[frame_idx]
                                        .rare()
                                        .cells
                                        .insert(*local_idx, cell.clone());
                                    cell
                                }
                            }
                            CaptureSource::Captured(cap_idx) => code(&self.frames, frame_idx)
                                .captures
                                .get(*cap_idx)
                                .cloned()
                                .ok_or(VmError::BadLocal(*cap_idx))?,
                        };
                        closure_captures.push(cell);
                    }
                    let compiled = CompiledClosure {
                        body,
                        captures: closure_captures,
                        chunk: Arc::clone(&code(&self.frames, frame_idx).chunk),
                        globals: self.frames[frame_idx]
                            .scope()
                            .unwrap_or_else(|| interp.globals())
                            .clone(),
                        fn_index: fn_idx,
                    };
                    self.stack.push(Value::Foreign(Arc::new(compiled)));
                }

                Op::Call(arity) => {
                    self.do_call(chunk, interp, host, arity, span, /*tail=*/ false)?;
                    if self.blocked {
                        self.blocked = false;
                        return Ok(Progress::Blocked);
                    }
                }
                Op::Arith(kind) => {
                    self.named(kind, interp.registry());
                    if !self.arith_in_place(interp, kind) {
                        self.do_call(chunk, interp, host, 2, span, false)?;
                        if self.blocked {
                            self.blocked = false;
                            return Ok(Progress::Blocked);
                        }
                    }
                }
                Op::TailCall(arity) => {
                    self.do_call(chunk, interp, host, arity, span, /*tail=*/ true)?;
                    if self.blocked {
                        self.blocked = false;
                        return Ok(Progress::Blocked);
                    }
                }
                Op::Return => {
                    let ret = self.stack.pop().ok_or(VmError::Underflow { ip: 0 })?;
                    // Drop locals for this frame.
                    let f = self.frames.pop().expect("Return with no active frame");
                    self.stack.truncate(f.locals_base);
                    if self.frames.is_empty() {
                        return Ok(Progress::Done(ret));
                    }
                    self.stack.push(ret);
                }

                Op::MakeList(n) => {
                    let len = self.stack.len();
                    if n > len {
                        return Err(VmError::Underflow { ip: 0 });
                    }
                    let items: Vec<Value> = self.stack.drain(len - n..).collect();
                    self.stack.push(Value::list(items));
                }

                Op::EvalSexp(idx) => {
                    // Tree-walker fallback. The const pool entry is
                    // a `Value::Sexp` (set up by the
                    // compiler's emit_eval_sexp). Lift back to a
                    // Spanned and call into the host interpreter.
                    let constant = code(&self.frames, frame_idx).chunk.consts.get(idx);
                    let Some((form, sp)) = constant.as_sexp() else {
                        return Err(VmError::Eval(crate::error::EvalError::native_fn(
                            Arc::<str>::from("vm:eval-sexp"),
                            "expected a Sexp constant in EvalSexp",
                            span,
                        )));
                    };
                    let spanned = tatara_lisp::Spanned::from_sexp_at(form, sp);
                    let result = interp.eval_sexp(&spanned, host)?;
                    self.stack.push(result);
                }

                Op::PushHandler {
                    catch_ip,
                    error_local,
                } => {
                    let stack_at_push = self.stack.len();
                    self.frames[frame_idx].rare().handlers.push(HandlerRecord {
                        catch_ip,
                        error_local,
                        stack_at_push,
                    });
                }
                Op::PopHandler => {
                    self.frames[frame_idx].rare().handlers.pop();
                }
            }
        }
    }

    /// Wrap the raw run loop so any propagating error gets routed
    /// through the nearest installed handler. Frames above the
    /// handler are unwound; the handler's frame jumps to its
    /// `catch_ip` with the error value stored at `error_local`.
    fn run_with_handlers<H: 'static, R: Reach<H>>(
        &mut self,
        chunk: &Arc<Chunk>,
        interp: &mut R,
        host: &mut H,
    ) -> Result<Progress, VmError> {
        loop {
            match self.run_inner(chunk, interp, host) {
                Ok(p) => return Ok(p),
                Err(VmError::Eval(eval_err)) if !eval_err.is_catchable() => {
                    return Err(VmError::Eval(eval_err));
                }
                Err(VmError::Eval(eval_err)) => {
                    let err_value = eval_err.caught_value();
                    if !self.unwind_to_handler(err_value) {
                        return Err(VmError::Eval(eval_err));
                    }
                }
                // Catchable, as on the tree-walker. A runaway still cannot
                // catch its own runaway: `burned` never resets, so a fuel
                // handler's first instruction refuses again and each handler
                // it reaches is spent in turn until the error leaves the
                // program, still a `BudgetExhausted` for a supervisor to see.
                // A depth refusal has popped the frames it counted by the
                // time its handler runs, so that handler has room.
                Err(e @ VmError::BudgetExhausted { .. }) => {
                    if !self.unwind_to_handler(vm_runtime_err_to_value(&e)) {
                        return Err(e);
                    }
                }
                Err(other) => {
                    let err_value = vm_runtime_err_to_value(&other);
                    if !self.unwind_to_handler(err_value) {
                        return Err(other);
                    }
                }
            }
        }
    }

    /// Find the nearest frame with at least one installed handler
    /// and jump to it. Pops every frame above; truncates the value
    /// stack to the handler's snapshot; stores `err_value` into the
    /// handler's `error_local`; sets the handler-frame's IP to
    /// `catch_ip`. Returns `false` if no handler is installed
    /// anywhere — caller propagates the error to the embedder.
    fn unwind_to_handler(&mut self, err_value: Value) -> bool {
        // Walk frames innermost → outermost looking for a handler.
        for frame_idx in (0..self.frames.len()).rev() {
            if self.frames[frame_idx]
                .rare
                .as_ref()
                .is_some_and(|rare| !rare.handlers.is_empty())
            {
                // Pop every frame above this one.
                while self.frames.len() > frame_idx + 1 {
                    let f = self.frames.pop().unwrap();
                    self.stack.truncate(f.locals_base);
                }
                // Pop the most recent handler from THIS frame.
                let handler = self.frames[frame_idx]
                    .rare()
                    .handlers
                    .pop()
                    .expect("handler present");
                // Truncate the value stack to whatever it was at
                // PushHandler time so handler logic starts clean.
                self.stack.truncate(handler.stack_at_push);
                // Store the error value into the handler's local slot.
                let abs = self.frames[frame_idx].locals_base + handler.error_local;
                // The slot may have been promoted to a cell.
                if let Some(cell) = self.frames[frame_idx].cell(handler.error_local).cloned() {
                    *cell.lock().unwrap() = err_value;
                } else if abs < self.stack.len() {
                    self.stack[abs] = err_value;
                } else {
                    // Grow the stack with nils until we can write.
                    while self.stack.len() <= abs {
                        self.stack.push(Value::Nil);
                    }
                    self.stack[abs] = err_value;
                }
                // Resume at the handler.
                self.frames[frame_idx].ip = handler.catch_ip;
                return true;
            }
        }
        false
    }

    fn pop_or_nil(&mut self) -> Value {
        self.stack.pop().unwrap_or(Value::Nil)
    }

    fn load_global<H: 'static, R: Reach<H>>(
        &mut self,
        interp: &R,
        frame_idx: usize,
        name_idx: usize,
        span: Span,
    ) -> Result<Value, VmError> {
        let frame = &self.frames[frame_idx];
        let chunk = &code(&self.frames, frame_idx).chunk;
        let env = frame.scope().unwrap_or_else(|| interp.globals());
        let key = (Arc::as_ptr(chunk) as usize, name_idx);
        let stamp = env.stamp();
        if let (Some(stamp), Some(hit)) = (stamp, self.globals.get(&key)) {
            if hit.stamp == stamp {
                return Ok(hit.value.clone());
            }
        }
        let name = chunk.names.get(name_idx);
        let value = env.lookup(name).ok_or_else(|| VmError::Unbound {
            name: name.to_string(),
            at: span,
        })?;
        if let Some(stamp) = stamp {
            let pin = Arc::downgrade(chunk);
            self.globals.insert(
                key,
                CachedGlobal {
                    stamp,
                    value: value.clone(),
                    _pin: pin,
                },
            );
        }
        Ok(value)
    }

    fn arith_in_place<H: 'static, R: Reach<H>>(&mut self, interp: &R, kind: Arith) -> bool {
        let [.., callee, a, b] = &self.stack[..] else {
            return false;
        };
        let result = Num::of(a)
            .zip(Num::of(b))
            .and_then(|(a, b)| kind.nums(a, b));
        let Some(result) = result.map(Num::value) else {
            return false;
        };
        let primitive = matches!(callee, Value::NativeFn(f)
            if &*f.name == kind.name() && f.arity.check(2).is_ok());
        if !primitive || !interp.registry().operator_intact(kind) {
            return false;
        }
        self.stack.truncate(self.stack.len() - 3);
        self.stack.push(result);
        true
    }

    fn do_call<H: 'static, R: Reach<H>>(
        &mut self,
        _chunk: &Chunk,
        interp: &mut R,
        host: &mut H,
        arity: usize,
        span: Span,
        tail: bool,
    ) -> Result<(), VmError> {
        let stack_len = self.stack.len();
        if stack_len < arity + 1 {
            return Err(VmError::Underflow { ip: 0 });
        }
        let callee_idx = stack_len - arity - 1;
        let callee = self.stack[callee_idx].clone();

        // At the top level, TailCall is structurally identical to
        // Call — there's no enclosing frame to fold into. Detect by
        // depth and downgrade so the rest of the dispatch is uniform.
        let tail = tail && self.frames.len() > 1;

        if let Some(spread) = self.spread(&callee, callee_idx) {
            let (cc, args) = spread;
            let arity = args.len();
            self.stack.truncate(callee_idx + 1);
            self.stack.extend(args);
            return self.invoke_compiled(cc, arity, span, tail);
        }

        if let (true, Value::Closure(c)) = (R::HANDS_OVER, &callee) {
            if let Some(cc) = compiled(c) {
                return self.invoke_compiled(Arc::new(cc), arity, span, tail);
            }
        }

        // Branch on callee kind.
        match &callee {
            // VM-compiled closure (Foreign-tagged CompiledClosure).
            Value::Foreign(any) => {
                if let Ok(cc) = any.clone().downcast::<CompiledClosure>() {
                    return self.invoke_compiled(cc, arity, span, tail);
                }
                // Other Foreign values aren't callable.
                Err(VmError::NotCallable {
                    kind: callee.type_name(),
                    at: span,
                })
            }
            // Native or tree-walker closure — go through the eval
            // crate's apply path. This is what makes every primitive
            // and every dynamically-loaded closure work uniformly.
            Value::NativeFn(_) | Value::Closure(_) => {
                // Drain args from the stack, then drop the callee
                // slot so nothing's left in callee_idx.
                let args: Vec<Value> = self.stack.drain(callee_idx + 1..).collect();
                self.stack.pop();
                // The retry copy, and only when there can be a retry.
                //
                // This used to be unconditional, and it was the second half
                // of the borrowed-`&[Value]` problem: the copy is a live
                // second reference to every argument for the duration of the
                // call, so even a primitive that receives its arguments by
                // value would read a refcount of 2 and copy. Every in-place
                // update in the runtime is unreachable through the VM while
                // this line runs for every call.
                //
                // Only a callee that can park needs it — see
                // `Interpreter::callee_may_park`, which is conservative in
                // the safe direction.
                let args_kept = if R::BLOCKS && interp.may_park(&callee) {
                    Some(args.clone())
                } else {
                    None
                };
                let result = interp.apply(&callee, args, host, span)?;
                if let Some(v) = handed(&result) {
                    if !R::HANDS_OVER {
                        return Err(VmError::Eval(if R::BLOCKS {
                            EvalError::native_fn(
                                crate::coroutine::YIELD,
                                "stands outside of a coroutine, so nothing takes the value",
                                span,
                            )
                        } else {
                            crate::eval::waits_in_callback(Some(crate::coroutine::YIELD), span)
                        }));
                    }
                    self.handed = Some(v);
                    self.blocked = true;
                    return Ok(());
                }
                if !R::BLOCKS && Self::is_park(&result) {
                    let word = match &callee {
                        Value::NativeFn(f) => Some(&*f.name),
                        _ => None,
                    };
                    return Err(VmError::Eval(crate::eval::waits_in_callback(word, span)));
                }
                if R::BLOCKS && Self::is_park(&result) {
                    // Put the stack back exactly as the Call found it and
                    // rewind to the Call itself, so `resume` re-executes it.
                    // Nothing about this attempt is retained — that is what
                    // makes the retry sound.
                    //
                    // A callee we proved cannot park, parking anyway, means
                    // the proof is wrong or a plain primitive called
                    // `Vm::park` by hand. Either way the arguments are gone
                    // and the retry would silently execute against a
                    // truncated stack, so refuse instead of guessing.
                    let Some(args_kept) = args_kept else {
                        return Err(VmError::ParkContract {
                            kind: callee.type_name(),
                            at: span,
                        });
                    };
                    self.stack.push(callee.clone());
                    self.stack.extend(args_kept);
                    let top = self.frames.len() - 1;
                    self.frames[top].ip -= 1;
                    self.blocked = true;
                    return Ok(());
                }
                self.stack.push(result);
                Ok(())
            }
            other => Err(VmError::NotCallable {
                kind: other.type_name(),
                at: span,
            }),
        }
    }

    fn spread(
        &self,
        callee: &Value,
        callee_idx: usize,
    ) -> Option<(Arc<CompiledClosure>, Vec<Value>)> {
        if !matches!(callee, Value::NativeFn(f) if &*f.name == "apply") {
            return None;
        }
        let [f, mid @ .., last] = &self.stack[callee_idx + 1..] else {
            return None;
        };
        let cc = match f {
            Value::Foreign(any) => any.clone().downcast::<CompiledClosure>().ok()?,
            Value::Closure(c) if self.scoped => Arc::new(compiled(c)?),
            _ => return None,
        };
        let mut args = mid.to_vec();
        match last {
            Value::Nil => {}
            Value::List(xs) => args.extend(xs.iter().cloned()),
            _ => return None,
        }
        Some((cc, args))
    }

    fn invoke_compiled(
        &mut self,
        cc: Arc<CompiledClosure>,
        arity: usize,
        span: Span,
        tail: bool,
    ) -> Result<(), VmError> {
        let scope = (self.scoped && cc.globals.frame_depth() > 1).then(|| cc.globals.clone());
        let body = cc.body.clone();
        let required = body.params.len();
        let has_rest = body.rest.is_some();
        if (has_rest && arity < required) || (!has_rest && arity != required) {
            return Err(VmError::Arity {
                expected: required,
                got: arity,
                rest: has_rest,
                at: span,
            });
        }

        let args_start = self.stack.len() - arity;
        if has_rest {
            let rest: Vec<Value> = self.stack.drain(args_start + required..).collect();
            self.stack.push(Value::list(rest));
        }
        let base = if tail && !self.frames.is_empty() {
            self.frames[self.frames.len() - 1].locals_base
        } else {
            args_start - 1
        };
        self.stack.drain(base..args_start);
        self.stack.resize(base + body.locals, Value::Nil);

        if tail && !self.frames.is_empty() {
            let frame_idx = self.frames.len() - 1;
            let f = &mut self.frames[frame_idx];
            f.func_ref = FnRef::Table(cc.fn_index);
            f.ip = 0;
            f.stack_base = f.locals_base + body.locals;
            f.end_cells();
            f.rare = Rare::of(scope, Cells::default(), Vec::new());
            f.cc = Code::Own(cc);
            crate::closed::settle_many();
        } else {
            let mut frame = Frame::of(cc, base);
            frame.rare = Rare::of(scope, Cells::default(), Vec::new());
            self.frames.push(frame);
        }
        Ok(())
    }

    pub(crate) fn runs(&mut self, cc: &CompiledClosure) -> bool {
        match &self.entry {
            Some((body, runs)) if Arc::ptr_eq(body, &cc.body) => *runs,
            _ => {
                let runs = !cc.reaches_eval_sexp();
                self.entry = Some((Arc::clone(&cc.body), runs));
                runs
            }
        }
    }

    pub(crate) fn call_back<H: 'static>(
        &mut self,
        cc: &Arc<CompiledClosure>,
        args: Vec<Value>,
        at: Span,
        registry: &FnRegistry<H>,
        expander: &tatara_lisp::SpannedExpander,
        host: &mut H,
    ) -> Result<Value, EvalError> {
        let _depth = registry
            .meter
            .enter(at)
            .map_err(|e| e.in_function(cc.body.name.as_ref()))?;
        #[cfg(not(target_family = "wasm"))]
        {
            stacker::maybe_grow(
                crate::eval::STACK_RED_ZONE,
                crate::eval::STACK_SEGMENT,
                || self.call_back_body(cc, args, at, registry, expander, host),
            )
        }
        #[cfg(target_family = "wasm")]
        {
            self.call_back_body(cc, args, at, registry, expander, host)
        }
    }

    pub(crate) fn turn<H: 'static>(
        &mut self,
        cc: &Arc<CompiledClosure>,
        sent: Value,
        at: Span,
        registry: &FnRegistry<H>,
        expander: &tatara_lisp::SpannedExpander,
        host: &mut H,
    ) -> Result<Turn, EvalError> {
        let _depth = registry
            .meter
            .enter(at)
            .map_err(|e| e.in_function(cc.body.name.as_ref()))?;
        #[cfg(not(target_family = "wasm"))]
        {
            stacker::maybe_grow(
                crate::eval::STACK_RED_ZONE,
                crate::eval::STACK_SEGMENT,
                || self.turn_body(cc, sent, at, registry, expander, host),
            )
        }
        #[cfg(target_family = "wasm")]
        {
            self.turn_body(cc, sent, at, registry, expander, host)
        }
    }

    fn turn_body<H: 'static>(
        &mut self,
        cc: &Arc<CompiledClosure>,
        sent: Value,
        at: Span,
        registry: &FnRegistry<H>,
        expander: &tatara_lisp::SpannedExpander,
        host: &mut H,
    ) -> Result<Turn, EvalError> {
        self.budget = Budget {
            quantum: None,
            ..registry.meter.budget
        };
        self.burned = registry.meter.spent();
        self.slice = 0;
        let chunk = Arc::clone(&cc.chunk);
        let globals = cc.globals.outermost();
        let mut reach = Callback::<H, true> {
            registry,
            expander,
            globals: &globals,
        };
        let entered = if self.started {
            self.stack.push(sent);
            Ok(())
        } else {
            self.started = true;
            let takes = usize::from(!cc.body.params.is_empty() || cc.body.rest.is_some());
            self.stack.push(Value::Nil);
            self.stack.extend(std::iter::once(sent).take(takes));
            self.invoke_compiled(Arc::clone(cc), takes, at, false)
        };
        let outcome = entered.and_then(|()| self.run_with_handlers(&chunk, &mut reach, host));
        registry.meter.set_spent(self.burned);
        match outcome {
            Ok(Progress::Done(v)) => Ok(Turn::Ended(v)),
            Ok(Progress::Yielded | Progress::Blocked) => self
                .handed
                .take()
                .map(Turn::Handed)
                .ok_or_else(|| VmError::Deadlocked.into_eval()),
            Err(e) => Err(e.into_eval()),
        }
    }

    fn call_back_body<H: 'static>(
        &mut self,
        cc: &Arc<CompiledClosure>,
        args: Vec<Value>,
        at: Span,
        registry: &FnRegistry<H>,
        expander: &tatara_lisp::SpannedExpander,
        host: &mut H,
    ) -> Result<Value, EvalError> {
        self.stack.clear();
        self.frames.clear();
        self.budget = Budget {
            quantum: None,
            ..registry.meter.budget
        };
        self.burned = registry.meter.spent();
        self.slice = 0;
        self.blocked = false;
        let arity = args.len();
        self.stack.push(Value::Nil);
        self.stack.extend(args);
        let chunk = Arc::clone(&cc.chunk);
        let mut reach = Callback::<H, false> {
            registry,
            expander,
            globals: &cc.globals,
        };
        let outcome = self
            .invoke_compiled(Arc::clone(cc), arity, at, false)
            .and_then(|()| self.run_with_handlers(&chunk, &mut reach, host));
        registry.meter.set_spent(self.burned);
        self.stack.clear();
        self.frames.clear();
        match outcome {
            Ok(Progress::Done(v)) => Ok(v),
            Ok(Progress::Yielded | Progress::Blocked) => Err(VmError::Deadlocked.into_eval()),
            Err(e) => Err(e.into_eval()),
        }
    }
}

impl Default for Vm {
    fn default() -> Self {
        Self::new()
    }
}

/// Convert a non-EvalError VM error (Underflow, BadLocal, Unbound,
/// NotCallable, Arity) into a `Value::Error` for handler routing.
impl VmError {
    /// A budget refusal as the tree-walker reports it:
    /// [`EvalError::BudgetExceeded`] with the same dimension, limit and
    /// function. `None` for every other variant.
    #[must_use]
    pub fn budget_as_eval(&self) -> Option<EvalError> {
        match self {
            Self::BudgetExhausted {
                limit,
                dimension,
                function,
                at,
                ..
            } => Some(EvalError::BudgetExceeded {
                dimension: *dimension,
                limit: *limit,
                function: function.clone(),
                at: *at,
            }),
            _ => None,
        }
    }

    pub(crate) fn into_eval(self) -> EvalError {
        match self {
            Self::Eval(inner) => inner,
            budget @ Self::BudgetExhausted { .. } => {
                budget.budget_as_eval().expect("a budget refusal")
            }
            Self::Unbound { name, at } => EvalError::unbound(name, at),
            Self::NotCallable { kind, at } => EvalError::NotCallable {
                value_kind: kind,
                at,
            },
            Self::Arity {
                expected,
                got,
                rest,
                at,
            } => EvalError::ArityMismatch {
                fn_name: Arc::from("<closure>"),
                expected: if rest {
                    crate::ffi::Arity::AtLeast(expected)
                } else {
                    crate::ffi::Arity::Exact(expected)
                },
                got,
                at,
            },
            other => EvalError::native_fn(
                Arc::<str>::from("vm"),
                format!("{other}"),
                Span::synthetic(),
            ),
        }
    }
}

fn vm_runtime_err_to_value(err: &VmError) -> Value {
    let (tag, message): (&str, String) = match err {
        VmError::Underflow { ip } => ("vm-underflow", format!("stack underflow at op {ip}")),
        VmError::Unbound { name, .. } => ("unbound-symbol", format!("unbound symbol `{name}`")),
        VmError::NotCallable { kind, .. } => (
            "not-callable",
            format!("value of type {kind} is not callable"),
        ),
        VmError::Arity { expected, got, .. } => (
            "arity-mismatch",
            format!("expected {expected} args, got {got}"),
        ),
        // The walker's tag and message, from the walker's own error, so a
        // `catch` cannot tell which executor ran it.
        VmError::BudgetExhausted { .. } => {
            let e = err.budget_as_eval().expect("a budget refusal");
            return Value::Error(Arc::new(crate::value::ErrorObj {
                tag: Arc::from(e.tag()),
                message: Arc::from(e.short_message()),
                data: Vec::new(),
            }));
        }
        // Also unreachable: `Deadlocked` is produced by `run`, which sits
        // ABOVE the handler path, so it never reaches this converter. And it
        // should not be catchable if it did — a park with no scheduler cannot
        // be recovered from, only re-architected by the caller.
        VmError::Deadlocked => (
            "deadlock",
            "a primitive parked with no scheduler to unblock it".to_string(),
        ),
        VmError::BadLocal(idx) => ("bad-local", format!("local index out of bounds: {idx}")),
        // Routable, unlike the two above: a `try`/`catch` around the offending
        // call should see it. It is an embedder bug — a primitive registered
        // on a non-parking path called `Vm::park` — and the Lisp author who
        // hits it is entitled to catch it and report it rather than lose the
        // whole run.
        VmError::ParkContract { kind, .. } => (
            "park-contract",
            format!("a {kind} that cannot park returned the park sentinel"),
        ),
        VmError::Eval(inner) => return inner.caught_value(),
    };
    Value::Error(Arc::new(crate::value::ErrorObj {
        tag: Arc::from(tag),
        message: Arc::from(message),
        data: Vec::new(),
    }))
}

/// Foreign-tagged compiled closure — the VM's native callable shape.
/// Wrapping in `Foreign` lets us pass it through `Value` (which is
/// shared with the tree-walker) without growing the `Value` enum.
///
/// A `CompiledClosure` is **self-contained**: it carries everything
/// needed to re-invoke the body in isolation:
///   - the compiled body (`body`);
///   - one upvalue cell per free variable (`captures`);
///   - the enclosing chunk (`chunk`) so opcode operands referencing
///     `consts` / `names` / `fn_table` resolve correctly;
///   - a snapshot of the host's globals env at MakeClosure time
///     (`globals`). `Env` is cheap to clone — frames are shared via
///     `Arc<Mutex<...>>`, so subsequent global definitions on the
///     host interpreter are still visible through this snapshot.
///
/// The self-contained shape is what lets a `Value::Foreign(CompiledClosure)`
/// flow into a native higher-order primitive (`map`, `filter`, ...) and
/// be invoked through `Caller::apply_value` — the apply path can spin
/// up a fresh `Vm` against just the closure + a `&mut H` host without
/// needing a re-entrant `&mut Interpreter` borrow.
#[derive(Clone)]
pub struct CompiledClosure {
    pub body: Arc<CompiledFn>,
    pub captures: Vec<Arc<Mutex<Value>>>,
    pub chunk: Arc<super::chunk::Chunk>,
    pub globals: crate::env::Env,
    /// The index of `body` in `chunk.fn_table`: what a parked closure records
    /// so a chunk recompiled from the same source can rebuild it.
    pub fn_index: usize,
}

pub(crate) enum Turn {
    Handed(Value),
    Ended(Value),
}

#[cfg(test)]
thread_local! {
    pub(crate) static LIFTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static CALLBACK_VMS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl CompiledClosure {
    /// Does running this closure's body reach an [`Op::EvalSexp`], in the body
    /// itself or in a lambda it makes?
    ///
    /// `EvalSexp` hands a form to the tree-walker against the globals only, so
    /// a fallback form in a callback (`delay`, `eval`) cannot see the
    /// callback's locals on the VM. The lift evaluates the whole source body on
    /// the walker, where it can; a closure that answers `true` is lifted when a
    /// native higher-order word calls it.
    #[must_use]
    pub fn reaches_eval_sexp(&self) -> bool {
        let mut pending: Vec<&CompiledFn> = vec![&self.body];
        while let Some(f) = pending.pop() {
            for op in &f.ops {
                match op {
                    Op::EvalSexp(_) => return true,
                    Op::MakeClosure(i) => {
                        pending.extend(self.chunk.fn_table.get(*i).map(|f| &**f));
                    }
                    _ => {}
                }
            }
        }
        false
    }

    /// Lift this VM-compiled closure to a tree-walker-shaped
    /// `crate::value::Closure`.
    ///
    /// A native higher-order primitive (`map`, `filter`, `foldl`, ...) calls a
    /// compiled closure on a VM it reuses for the whole traversal
    /// (`Caller::apply_value`). The lift remains for the two cases that VM
    /// cannot honour: a body that [reaches `EvalSexp`](Self::reaches_eval_sexp),
    /// and an interpreter with a call observer, which reports tree-walker
    /// activations the VM does not make.
    ///
    /// The lifted closure carries:
    ///   - the original Spanned body (preserved by the compiler in
    ///     `body.source_body`);
    ///   - a `captured_env` synthesized from the closure's positional
    ///     captures + the host globals snapshot.
    ///
    /// Mutation note: `set!` performed inside the lifted closure
    /// writes to the lifted `captured_env`, NOT to the original
    /// upvalue cells. A closure run on the VM writes the cells.
    pub fn lift_to_closure(&self) -> Arc<crate::value::Closure> {
        #[cfg(test)]
        LIFTS.with(|n| n.set(n.get() + 1));
        let mut captured_env = self.globals.clone();
        captured_env.push();
        for ((name, _), cell) in self.body.captures.iter().zip(self.captures.iter()) {
            let v = cell.lock().unwrap().clone();
            captured_env.define(name.clone(), v);
        }
        Arc::new(crate::value::Closure {
            params: self.body.params.clone(),
            rest: self.body.rest.clone(),
            body: self.body.source_body.clone(),
            captured_env,
            source: self.body.source_span,
            name: None,
        })
    }
}

impl std::fmt::Debug for CompiledClosure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledClosure")
            .field("params", &self.body.params)
            .field("ops_len", &self.body.ops.len())
            .field("captures", &self.captures.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::install_full_stdlib_with;
    use crate::vm::compile::compile_program;
    use crate::Interpreter;
    use tatara_lisp::read_spanned;

    struct NoHost;

    /// Helper: read + compile + run via VM, return final Value.
    fn run_vm(src: &str) -> Value {
        let mut i: Interpreter<NoHost> = Interpreter::new();
        install_full_stdlib_with(&mut i, &mut NoHost);
        let forms = read_spanned(src).unwrap();
        // Macroexpand first so the VM never sees defmacro-introduced
        // syntax — the same register-then-expand handshake `eval_program_vm`
        // runs, via the one method that spells it out.
        let expanded = i.expand_program(&forms, &mut NoHost).unwrap();
        let chunk = compile_program(&expanded).unwrap();
        let mut vm = Vm::new();
        vm.run(&chunk, &mut i, &mut NoHost).unwrap()
    }

    #[test]
    fn run_int_literal() {
        assert!(matches!(run_vm("42"), Value::Int(42)));
    }

    #[test]
    fn run_arithmetic_via_native_add() {
        assert!(matches!(run_vm("(+ 1 2 3)"), Value::Int(6)));
    }

    #[test]
    fn run_if_picks_branch() {
        assert!(matches!(run_vm("(if #t 100 200)"), Value::Int(100)));
        assert!(matches!(run_vm("(if #f 100 200)"), Value::Int(200)));
    }

    #[test]
    fn run_let_binds_and_uses() {
        assert!(matches!(
            run_vm("(let ((x 10) (y 20)) (+ x y))"),
            Value::Int(30)
        ));
    }

    #[test]
    fn run_define_then_use() {
        assert!(matches!(run_vm("(define x 99) x"), Value::Int(99)));
    }

    #[test]
    fn run_define_function_shorthand() {
        assert!(matches!(
            run_vm("(define (sq x) (* x x)) (sq 7)"),
            Value::Int(49)
        ));
    }

    #[test]
    fn run_lambda_inline_application() {
        assert!(matches!(
            run_vm("((lambda (x y) (+ x y)) 3 4)"),
            Value::Int(7)
        ));
    }

    #[test]
    fn run_recursion_via_global_define() {
        let v = run_vm(
            "(define (fact n)
               (if (= n 0) 1 (* n (fact (- n 1)))))
             (fact 6)",
        );
        assert!(matches!(v, Value::Int(720)));
    }

    #[test]
    fn run_begin_returns_last() {
        assert!(matches!(run_vm("(begin 1 2 3)"), Value::Int(3)));
    }

    #[test]
    fn run_and_short_circuits() {
        // (and #t 5) → 5 (last truthy wins).
        assert!(matches!(run_vm("(and #t 5)"), Value::Int(5)));
        assert!(matches!(run_vm("(and #f 5)"), Value::Bool(false)));
    }

    #[test]
    fn run_or_short_circuits() {
        assert!(matches!(run_vm("(or #f 7)"), Value::Int(7)));
        assert!(matches!(run_vm("(or #f #f)"), Value::Bool(false)));
    }

    #[test]
    fn run_not_inverts() {
        assert!(matches!(run_vm("(not #t)"), Value::Bool(false)));
        assert!(matches!(run_vm("(not #f)"), Value::Bool(true)));
    }

    #[test]
    fn run_quoted_symbol_passes_through() {
        let v = run_vm("'foo");
        assert!(matches!(v, Value::Symbol(s) if &*s == "foo"));
    }

    #[test]
    fn run_set_mutates_global() {
        assert!(matches!(
            run_vm("(define x 1) (set! x 99) x"),
            Value::Int(99)
        ));
    }

    #[test]
    fn run_tail_call_loops_in_constant_space() {
        // Tail-call optimized recursion. Without TCO this would
        // stack-overflow at ~10k frames; with TCO it runs in O(1)
        // stack space. Only test 50_000 iterations to keep this
        // CI-fast — the principle is proved.
        let v = run_vm(
            "(define (loop n) (if (= n 0) :done (loop (- n 1))))
             (loop 50000)",
        );
        assert!(matches!(v, Value::Keyword(s) if &*s == "done"));
    }

    // ── VM Phase 3: closure capture of outer locals ───────────────

    #[test]
    fn closure_captures_outer_let_local() {
        // (let ((x 10)) ((lambda (y) (+ x y)) 5)) → 15
        // Without capture-aware compilation this would fail with
        // "unbound symbol x" in the lambda body.
        let v = run_vm("(let ((x 10)) ((lambda (y) (+ x y)) 5))");
        assert!(matches!(v, Value::Int(15)));
    }

    #[test]
    fn closure_returned_from_let_still_sees_captured() {
        // Classic make-adder pattern: closure outlives the
        // enclosing scope. Captures must be by-cell (Arc<Mutex>),
        // not by-frame-position, so the lambda still resolves x
        // after the let frame is gone.
        let v = run_vm(
            "(define (make-adder n) (lambda (x) (+ x n)))
             ((make-adder 10) 32)",
        );
        assert!(matches!(v, Value::Int(42)));
    }

    #[test]
    fn nested_closures_chain_captures() {
        // (let ((x 5))
        //   (let ((f (lambda (a) (lambda (b) (+ x a b)))))
        //     ((f 3) 4)))
        // → 5 + 3 + 4 = 12. The inner lambda captures x via the
        // outer lambda's captures (chained), and a directly from the
        // outer lambda's locals.
        let v = run_vm(
            "(let ((x 5))
               (let ((f (lambda (a) (lambda (b) (+ x a b)))))
                 ((f 3) 4)))",
        );
        assert!(matches!(v, Value::Int(12)));
    }

    // ── VM Phase 4: try / catch ────────────────────────────────────

    #[test]
    fn try_returns_body_value_when_no_throw() {
        let v = run_vm(
            "(try
               (+ 1 2 3)
               (catch (e) :unreachable))",
        );
        assert!(matches!(v, Value::Int(6)));
    }

    #[test]
    fn try_catches_user_throw() {
        let v = run_vm(
            "(try
               (throw (ex-info \"boom\" (list)))
               (catch (e) (error-message e)))",
        );
        match v {
            Value::Str(s) => assert_eq!(&*s, "boom"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn try_catches_runtime_error() {
        // Type mismatch from a primitive — Rust-side error, not user
        // throw. The VM converts it to a Value::Error and routes
        // through the handler.
        let v = run_vm(
            "(try
               (+ 1 \"oops\")
               (catch (e) (error-tag e)))",
        );
        // type-mismatch is the canonical tag for type errors.
        match v {
            Value::Keyword(s) => assert_eq!(&*s, "type-mismatch"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn try_inside_a_function_body() {
        // The try frame is the lambda's frame, not the top-level.
        // Verifies handler unwinding when the inner frame is the
        // one with the handler installed.
        let v = run_vm(
            "(define (safe-div a b)
               (try
                 (/ a b)
                 (catch (e) :div-failed)))
             (safe-div 10 0)",
        );
        assert!(matches!(v, Value::Keyword(s) if &*s == "div-failed"));
    }

    #[test]
    fn nested_try_inner_catches_first() {
        let v = run_vm(
            "(try
               (try
                 (throw (ex-info \"inner\" (list)))
                 (catch (e) :inner-caught))
               (catch (e) :outer-caught))",
        );
        assert!(matches!(v, Value::Keyword(s) if &*s == "inner-caught"));
    }

    // ── VM Phase 5: tree-walker fallback ───────────────────────────

    #[test]
    fn vm_falls_back_to_tree_walker_for_quasi_quote() {
        // Quasi-quote isn't a VM opcode; the compiler emits EvalSexp,
        // which dispatches the form through Interpreter::eval_spanned
        // at runtime. The dispatch only sees globals (not VM locals)
        // — that's an acknowledged limitation of EvalSexp fallback.
        // Use a (define) so x is a global the tree-walker can see.
        let v = run_vm("(define x 99) `(a ,x c)");
        match v {
            Value::List(xs) => {
                assert_eq!(xs.len(), 3);
                assert!(matches!(&xs[1], Value::Int(99)));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn vm_falls_back_for_eval() {
        // (eval '(+ 1 2 3)) — runtime metaprogramming, falls back.
        let v = run_vm("(eval '(+ 1 2 3))");
        assert!(matches!(v, Value::Int(6)));
    }

    #[test]
    fn vm_falls_back_for_macroexpand() {
        // The macroexpand introspection special form is in the
        // fallback list; the VM defers to the tree-walker.
        let v = run_vm(
            "(defmacro twice (x) `(* ,x 2))
             (macroexpand-1 '(twice 7))",
        );
        // (twice 7) → (* 7 2) — list-shape with three symbol/int
        // elements.
        match v {
            Value::List(xs) => assert_eq!(xs.len(), 3),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn try_handler_can_rethrow_to_outer() {
        let v = run_vm(
            "(try
               (try
                 (throw (ex-info \"first\" (list)))
                 (catch (e) (throw (ex-info \"rethrown\" (list)))))
               (catch (e) (error-message e)))",
        );
        match v {
            Value::Str(s) => assert_eq!(&*s, "rethrown"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn closure_set_on_captured_propagates() {
        // Two closures sharing the same outer binding. Setting x
        // through one should be visible through the other (the
        // captures are by-reference cells).
        let v = run_vm(
            "(define get (let ((x 0))
                           (define setter (lambda (v) (set! x v)))
                           (define getter (lambda () x))
                           (setter 42)
                           getter))
             (get)",
        );
        assert!(matches!(v, Value::Int(42)));
    }

    // ---- bounded, catchable failure -----------------------------------
    //
    // The prerequisite for supervision. Measured before this landed: deep
    // recursion SIGABRTs the OS process and a `try`/`catch` around it does
    // NOT intercept, while the same handler catches a division by zero. A
    // supervisor had nothing to catch and nothing to restart.

    fn run_with(src: &str, budget: Budget) -> Result<Value, VmError> {
        let forms = tatara_lisp::read_spanned(src).expect("parse");
        let expanded = forms;
        let chunk = Arc::new(compile_program(&expanded).expect("compile"));
        let mut interp = Interpreter::new();
        crate::install_primitives(&mut interp);
        let mut vm = Vm::with_budget(budget);
        vm.run(&chunk, &mut interp, &mut ())
    }

    #[test]
    fn no_handler_sees_a_fatal_error_on_the_vm() {
        for src in [
            "(try (breach) (catch (e) :caught))",
            "(try (try (breach) (catch (e) :inner)) (catch (e) :outer))",
            "(define (f) (breach)) (try (f) (catch (e) :caught))",
        ] {
            let forms = tatara_lisp::read_spanned(src).expect("parse");
            let chunk = Arc::new(compile_program(&forms).expect("compile"));
            let mut interp = Interpreter::new();
            crate::install_primitives(&mut interp);
            interp.register_fn(
                "breach",
                crate::ffi::Arity::Exact(0),
                |_: &[Value], _: &mut (), at| {
                    Err(crate::EvalError::fatal(
                        "breach",
                        "the frame does not grant it",
                        at,
                    ))
                },
            );
            let err = Vm::with_budget(Budget::default())
                .run(&chunk, &mut interp, &mut ())
                .expect_err("a fatal error must leave every try");
            assert!(
                matches!(&err, VmError::Eval(crate::EvalError::Fatal { kind, .. }) if &**kind == "breach"),
                "{src}: {err:?}"
            );
        }
    }

    /// A runaway loop returns a TYPED ERROR rather than running forever or
    /// aborting the process.
    #[test]
    fn fuel_exhaustion_is_a_typed_error() {
        let budget = Budget {
            fuel: Some(10_000),
            max_depth: None,
            quantum: None,
        };
        let err = run_with("(define (spin n) (spin (+ n 1))) (spin 0)", budget)
            .expect_err("a runaway must not run forever");
        assert!(
            matches!(err, VmError::BudgetExhausted { what, .. } if what.contains("fuel")),
            "expected fuel exhaustion, got {err:?}"
        );
    }

    /// Depth is a SEPARATE dimension: fuel bounds time, depth bounds space,
    /// and neither implies the other.

    // ── parking: Progress::Blocked ──────────────────────────────────────
    //
    // A blocking primitive is the mechanism a scheduler needs to make
    // waiting free. The tests below check the two halves that make it
    // sound: the VM must RE-RUN the parked call, and it must re-run it
    // against a stack and ip that are byte-for-byte what the call found.

    /// A primitive that parks the first `n` times it is called, then returns
    /// the sum of its arguments. Modelled on a mailbox: empty, empty, ready.
    fn install_parking_prim(interp: &mut Interpreter<std::cell::Cell<usize>>) {
        interp.register_fn(
            "wait-then-add",
            crate::ffi::Arity::Exact(2),
            |args: &[Value], host: &mut std::cell::Cell<usize>, _span: Span| {
                let remaining = host.get();
                if remaining > 0 {
                    host.set(remaining - 1);
                    // Park WITHOUT consuming: the contract in `Park`'s docs.
                    return Ok(Vm::park());
                }
                match (&args[0], &args[1]) {
                    (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a + b)),
                    _ => Ok(Value::Nil),
                }
            },
        );
    }

    /// The core claim: a parked call is re-executed, and it eventually
    /// succeeds with the arguments it originally had.
    #[test]
    fn a_parked_primitive_is_retried_with_its_original_arguments() {
        let chunk = compile("(wait-then-add 20 22)");
        let mut host = std::cell::Cell::new(2usize);
        let mut interp: Interpreter<std::cell::Cell<usize>> = Interpreter::new();
        install_parking_prim(&mut interp);

        let mut vm = Vm::new();
        let mut blocks = 0;
        let mut progress = vm
            .step(chunk.clone(), &mut interp, &mut host)
            .expect("step");
        loop {
            match progress {
                Progress::Blocked => {
                    blocks += 1;
                    assert!(blocks < 10, "did not converge");
                    progress = vm
                        .resume(chunk.clone(), &mut interp, &mut host)
                        .expect("resume");
                }
                Progress::Yielded => {
                    progress = vm
                        .resume(chunk.clone(), &mut interp, &mut host)
                        .expect("resume");
                }
                Progress::Done(v) => {
                    assert!(matches!(v, Value::Int(42)), "got {v:?}");
                    break;
                }
            }
        }
        assert_eq!(
            blocks, 2,
            "the primitive parked twice, so the VM must have blocked twice"
        );
    }

    /// Anti-vacuity for the test above: with nothing to wait for, the same
    /// program must NOT block. Otherwise `blocks == 2` could be an artifact
    /// of the harness rather than the primitive.
    #[test]
    fn a_primitive_that_does_not_park_does_not_block() {
        let chunk = compile("(wait-then-add 20 22)");
        let mut host = std::cell::Cell::new(0usize);
        let mut interp: Interpreter<std::cell::Cell<usize>> = Interpreter::new();
        install_parking_prim(&mut interp);
        let mut vm = Vm::new();
        let p = vm.step(chunk, &mut interp, &mut host).expect("step");
        assert!(
            matches!(p, Progress::Done(Value::Int(42))),
            "expected an immediate answer, got {p:?}"
        );
    }

    /// **`run` has no scheduler, so a park there is a deadlock and must say
    /// so.** The alternative — spinning, or quietly yielding nil — turns a
    /// diagnosable hang into an inexplicable one.
    // ── the two-phase form: waiting that CANNOT consume ─────────────────

    /// A mailbox as a host, so `ready` and `call` have something real to
    /// disagree about.
    #[derive(Default)]
    struct Mail {
        queue: std::collections::VecDeque<i64>,
        /// How many times `call` actually ran. If `call` ever ran while the
        /// queue was empty, the split is not doing its job.
        calls: usize,
    }

    fn install_awaitable_take(interp: &mut Interpreter<Mail>) {
        interp.register_awaitable_fn(
            "take",
            crate::ffi::Arity::Exact(0),
            // READY: immutable host. This signature IS the guarantee — see
            // `register_awaitable_fn`'s `compile_fail` doctest.
            |_args: &[Value], mail: &Mail| !mail.queue.is_empty(),
            // CALL: only reached when ready, so it has no reason to park.
            |_args: &[Value], mail: &mut Mail, _span| {
                mail.calls += 1;
                Ok(Value::Int(mail.queue.pop_front().expect("ready said yes")))
            },
        );
    }

    /// The two-phase primitive parks while empty and takes exactly once —
    /// and, crucially, `call` never runs during the parked attempts.
    #[test]
    fn an_awaitable_primitive_parks_while_not_ready_then_takes_once() {
        let chunk = compile("(take)");
        let mut mail = Mail::default();
        let mut interp: Interpreter<Mail> = Interpreter::new();
        install_awaitable_take(&mut interp);

        let mut vm = Vm::new();
        let mut progress = vm
            .step(chunk.clone(), &mut interp, &mut mail)
            .expect("step");
        assert!(
            matches!(progress, Progress::Blocked),
            "an empty queue must park, got {progress:?}"
        );

        for _ in 0..2 {
            progress = vm
                .resume(chunk.clone(), &mut interp, &mut mail)
                .expect("resume");
            assert!(matches!(progress, Progress::Blocked));
        }
        assert_eq!(
            mail.calls, 0,
            "three park attempts must have consumed nothing — the property the \
             one-phase form could only promise in a doc comment"
        );

        mail.queue.push_back(77);
        progress = vm.resume(chunk, &mut interp, &mut mail).expect("resume");
        assert!(
            matches!(progress, Progress::Done(Value::Int(77))),
            "got {progress:?}"
        );
        assert_eq!(mail.calls, 1, "and taken exactly once");
        assert!(mail.queue.is_empty());
    }

    fn told_later(src: &str) -> Result<(Value, usize), VmError> {
        let chunk = compile(src);
        let mut interp: Interpreter<Mail> = Interpreter::new();
        crate::install_full_stdlib_with(&mut interp, &mut Mail::default());
        install_awaitable_take(&mut interp);
        let mut host = Mail::default();
        let mut vm = Vm::new();
        let mut waits = 0;
        let mut progress = vm.step(chunk.clone(), &mut interp, &mut host)?;
        loop {
            match progress {
                Progress::Done(v) => return Ok((v, waits)),
                Progress::Blocked => {
                    waits += 1;
                    assert!(waits < 10, "never woke");
                    host.queue.push_back(7);
                }
                Progress::Yielded => {}
            }
            progress = vm.resume(chunk.clone(), &mut interp, &mut host)?;
        }
    }

    #[test]
    fn a_wait_inside_an_applied_function_parks_and_wakes_once() {
        for src in [
            "(apply (lambda (x) (+ x (take))) (list 35))",
            "(apply (lambda (x y) (+ x y (take))) 30 (list 5))",
            "((lambda (f) (+ 0 (apply f (list)))) (lambda () (+ 35 (take))))",
        ] {
            let (v, waits) = told_later(src).expect(src);
            assert!(matches!(v, Value::Int(42)), "{src}: got {v:?}");
            assert_eq!(waits, 1, "{src}");
        }
    }

    #[test]
    fn a_wait_inside_a_callback_is_refused_by_name_and_never_a_value() {
        for src in [
            "(map (lambda (x) (take)) (list 1))",
            "(map (lambda (x) (+ x (take))) (list 1))",
            "(reduce (lambda (a x) (+ a (take))) 0 (list 1))",
            "(map take (list))",
            "(map (lambda (x) (begin (take) 1)) (list 1))",
            "((eval '(lambda (f) (+ 1 (take)))) 0)",
        ] {
            match told_later(src) {
                Err(e) => assert!(e.to_string().contains("would wait inside"), "{src}: {e}"),
                Ok((v, _)) => assert_eq!(src, "(map take (list))", "leaked {v:?}"),
            }
        }
    }

    /// Anti-vacuity: an awaitable whose `ready` is always true must NOT park.
    /// Otherwise the parking above could be unconditional.
    #[test]
    fn an_awaitable_that_is_always_ready_does_not_park() {
        let chunk = compile("(always)");
        let mut mail = Mail::default();
        let mut interp: Interpreter<Mail> = Interpreter::new();
        interp.register_awaitable_fn(
            "always",
            crate::ffi::Arity::Exact(0),
            |_args: &[Value], _mail: &Mail| true,
            |_args: &[Value], _mail: &mut Mail, _span| Ok(Value::Int(5)),
        );
        let p = Vm::new().step(chunk, &mut interp, &mut mail).expect("step");
        assert!(matches!(p, Progress::Done(Value::Int(5))), "got {p:?}");
    }

    #[test]
    fn parking_without_a_scheduler_is_a_named_deadlock() {
        let chunk = compile("(wait-then-add 1 2)");
        let mut host = std::cell::Cell::new(1usize);
        let mut interp: Interpreter<std::cell::Cell<usize>> = Interpreter::new();
        install_parking_prim(&mut interp);
        let mut vm = Vm::new();
        let err = vm
            .run(&chunk, &mut interp, &mut host)
            .expect_err("must deadlock");
        assert!(
            matches!(err, VmError::Deadlocked),
            "expected Deadlocked, got {err:?}"
        );
    }

    /// The stack must be restored *exactly*, which means a park inside a
    /// larger expression leaves the surrounding computation intact. If the
    /// restore were off by one slot, this returns the wrong number rather
    /// than failing loudly — which is why the assertion is on the value.
    #[test]
    fn a_park_inside_a_larger_expression_restores_the_whole_stack() {
        let chunk = compile("(+ 100 (wait-then-add 20 22) 1000)");
        let c = chunk.clone();
        let mut host = std::cell::Cell::new(3usize);
        let mut interp: Interpreter<std::cell::Cell<usize>> = Interpreter::new();
        crate::install_primitives(&mut interp);
        install_parking_prim(&mut interp);
        let mut vm = Vm::new();
        let mut progress = vm.step(c, &mut interp, &mut host).expect("step");
        for _ in 0..20 {
            match progress {
                Progress::Done(v) => {
                    assert!(matches!(v, Value::Int(1142)), "got {v:?}");
                    return;
                }
                _ => {
                    progress = vm
                        .resume(chunk.clone(), &mut interp, &mut host)
                        .expect("resume")
                }
            }
        }
        panic!("did not converge: {progress:?}");
    }

    /// The other side of the argument-preservation trade: a callee registered
    /// through `register_owned_fn` has consumed its arguments by taking them,
    /// so the VM does not keep a retry copy — and if such a primitive parks
    /// anyway, there is nothing sound left to do. It must refuse by name.
    ///
    /// The pairing with `a_parked_primitive_is_retried_with_its_original_arguments`
    /// is the gate: the same program, the same `Vm::park()` call, registered
    /// two different ways — through `register_fn` it retries and reaches 42,
    /// through `register_owned_fn` it is refused. Either half alone would be
    /// satisfied by a VM that always retried, or by one that never did.
    ///
    /// RED RUN 2026-08-13: `FnImpl::may_park` widened to `true` for `Owned`
    /// (i.e. the VM keeps a retry copy for owned calls too). This test fails —
    /// `expected ParkContract, got Ok(Blocked)` — and the byte-count gate in
    /// `tests/owned_args.rs` goes red with it, because that retry copy is
    /// exactly the second reference that hides uniqueness.
    #[test]
    fn an_owned_primitive_that_parks_is_refused_by_name() {
        let chunk = compile("(owned-parker 20 22)");
        let mut host = std::cell::Cell::new(2usize);
        let mut interp: Interpreter<std::cell::Cell<usize>> = Interpreter::new();
        interp.register_owned_fn(
            "owned-parker",
            crate::ffi::Arity::Exact(2),
            // Consuming is not optional here — the arguments arrived by value.
            |_args: Vec<Value>, _host: &mut std::cell::Cell<usize>, _span: Span| Ok(Vm::park()),
        );

        let mut vm = Vm::new();
        let err = vm
            .step(chunk, &mut interp, &mut host)
            .expect_err("an owned primitive must not be allowed to park");
        assert!(
            matches!(err, VmError::ParkContract { .. }),
            "expected ParkContract, got {err:?}"
        );
    }

    #[test]
    fn depth_exhaustion_is_a_typed_error_independent_of_fuel() {
        let budget = Budget {
            fuel: None,
            max_depth: Some(64),
            quantum: None,
        };
        let err = run_with("(define (deep n) (+ 1 (deep (+ n 1)))) (deep 0)", budget)
            .expect_err("unbounded recursion must be stopped");
        assert!(
            matches!(err, VmError::BudgetExhausted { what, .. } if what.contains("depth")),
            "expected depth exhaustion, got {err:?}"
        );
    }

    /// **A runaway cannot catch its own runaway.** A `try` observes exhausted
    /// fuel, but the handler's first instruction refuses again, so the error
    /// leaves the program — still `BudgetExhausted`, for the supervisor.
    #[test]
    fn a_user_handler_cannot_spend_past_exhausted_fuel() {
        let budget = Budget {
            fuel: Some(10_000),
            max_depth: None,
            quantum: None,
        };
        let err = run_with(
            "(define (spin n) (spin (+ n 1))) (try (spin 0) (catch (e) 42))",
            budget,
        )
        .expect_err("try/catch must not swallow a budget error");
        assert!(
            matches!(err, VmError::BudgetExhausted { .. }),
            "got {err:?}"
        );
    }

    /// A depth refusal IS caught, as on the tree-walker: the frames it
    /// counted are unwound by the time the handler runs. Red run: with the
    /// `BudgetExhausted` arm in `run_with_handlers` restored to
    /// `return Err(e)`, this failed with the error escaping the `try`.
    #[test]
    fn a_user_handler_catches_a_depth_refusal() {
        let budget = Budget {
            fuel: None,
            max_depth: Some(64),
            quantum: None,
        };
        let v = run_with(
            "(define (f n) (if (= n 0) 0 (+ 1 (f (- n 1))))) (try (f 1000) (catch (e) (error-tag e)))",
            budget,
        )
        .expect("caught");
        assert_eq!(format!("{v}"), ":depth-exceeded");
    }

    /// Anti-vacuity: an ORDINARY error must still be catchable. If the
    /// change above made everything uncatchable, the test above would pass
    /// for the wrong reason.
    #[test]
    fn ordinary_errors_are_still_catchable() {
        let v = run_with("(try (/ 1 0) (catch (e) 42))", Budget::default())
            .expect("an ordinary error must still route to a handler");
        assert!(matches!(v, Value::Int(42)), "got {v:?}");
    }

    /// Anti-vacuity: the budget must not break normal programs. A guard
    /// that stopped everything would pass every failure test above.
    #[test]
    fn a_normal_program_runs_under_the_default_budget() {
        let v = run_with(
            "(define (fact n) (if (< n 2) 1 (* n (fact (- n 1))))) (fact 10)",
            Budget::default(),
        )
        .expect("a normal program must run");
        assert!(matches!(v, Value::Int(3628800)), "got {v:?}");
    }

    /// And `unbounded` really is unbounded — the guard is opt-out, so an
    /// embedder with its own supervision is not forced into ours.
    #[test]
    fn an_unbounded_budget_imposes_no_limit() {
        let v = run_with(
            "(define (loop n) (if (= n 0) 7 (loop (- n 1)))) (loop 100000)",
            Budget::unbounded(),
        )
        .expect("unbounded must not stop a long tail-recursive run");
        assert!(matches!(v, Value::Int(7)), "got {v:?}");
    }

    /// Cost is observable, per §0's rule that an invisible cost is the one
    /// unacceptable outcome.
    #[test]
    fn work_done_is_reported() {
        let forms = tatara_lisp::read_spanned("(+ 1 2)").expect("parse");
        let chunk = Arc::new(compile_program(&forms).expect("compile"));
        let mut interp = Interpreter::new();
        crate::install_primitives(&mut interp);
        let mut vm = Vm::new();
        vm.run(&chunk, &mut interp, &mut ()).expect("run");
        assert!(vm.burned() > 0, "the VM reported doing no work");
    }

    // ---- preemption: the scheduler mechanism --------------------------
    //
    // The reduction counter that bounds failure is the same counter that
    // preempts. One mechanism, read two ways: a total ceiling (fuel) and a
    // per-slice ceiling (quantum). This is possible only because the VM's
    // frame stack is a heap Vec — a tree-walker's continuation lives on the
    // host stack and cannot be parked.

    fn compile(src: &str) -> Arc<Chunk> {
        let forms = tatara_lisp::read_spanned(src).expect("parse");
        Arc::new(compile_program(&forms).expect("compile"))
    }

    /// A long computation PARKS at the quantum with its state intact, and
    /// resuming reaches the same answer.
    #[test]
    fn a_long_run_parks_at_the_quantum_and_resumes_to_the_right_answer() {
        let chunk =
            compile("(define (loop n acc) (if (= n 0) acc (loop (- n 1) (+ acc 1)))) (loop 200 0)");
        let mut interp = Interpreter::new();
        crate::install_primitives(&mut interp);
        let mut vm = Vm::with_budget(Budget::preemptive(50));

        let mut parks = 0usize;
        let answer = loop {
            match vm.step(chunk.clone(), &mut interp, &mut ()).expect("step") {
                Progress::Blocked => panic!("no primitive in this test parks"),
                Progress::Yielded => {
                    parks += 1;
                    assert!(parks < 10_000, "never finished");
                }
                Progress::Done(v) => break v,
            }
        };
        assert!(
            parks > 0,
            "a 200-iteration loop must park under a 50-reduction quantum"
        );
        assert!(matches!(answer, Value::Int(200)), "got {answer:?}");
    }

    /// **No yield points in user code.** The program contains nothing that
    /// asks to be interrupted — it is a tight arithmetic loop — and it is
    /// preempted anyway. That is the property cooperative async does not
    /// have: there, a CPU-bound task starves its executor.
    #[test]
    fn a_tight_loop_with_no_await_points_is_still_preempted() {
        let chunk = compile("(define (spin n) (if (= n 0) 42 (spin (- n 1)))) (spin 500)");
        let mut interp = Interpreter::new();
        crate::install_primitives(&mut interp);
        let mut vm = Vm::with_budget(Budget::preemptive(20));
        let first = vm.step(chunk, &mut interp, &mut ()).expect("step");
        assert!(
            matches!(first, Progress::Yielded),
            "a tight loop must be preemptible without cooperating"
        );
    }

    /// Round-robin over several fibers: none may starve. This is the whole
    /// fairness property, tested rather than asserted.
    #[test]
    fn round_robin_makes_progress_on_every_fiber() {
        let mut interp = Interpreter::new();
        crate::install_primitives(&mut interp);

        // Three fibers with very different workloads. The largest must not
        // prevent the others from finishing.
        let work = [
            ("(define (a n) (if (= n 0) 1 (a (- n 1)))) (a 400)", 1i64),
            ("(define (b n) (if (= n 0) 2 (b (- n 1)))) (b 30)", 2i64),
            ("(define (c n) (if (= n 0) 3 (c (- n 1)))) (c 150)", 3i64),
        ];
        let mut fibers: Vec<(Arc<Chunk>, Vm, Option<i64>)> = work
            .iter()
            .map(|(src, _)| (compile(src), Vm::with_budget(Budget::preemptive(25)), None))
            .collect();

        // Drive round-robin until all are done.
        let mut rounds = 0usize;
        while fibers.iter().any(|(_, _, done)| done.is_none()) {
            rounds += 1;
            assert!(rounds < 10_000, "scheduler did not converge");
            for (chunk, vm, done) in fibers.iter_mut() {
                if done.is_some() {
                    continue;
                }
                match vm.step(chunk.clone(), &mut interp, &mut ()).expect("step") {
                    Progress::Blocked => panic!("no primitive in this test parks"),
                    Progress::Yielded => {}
                    Progress::Done(Value::Int(v)) => *done = Some(v),
                    Progress::Done(other) => panic!("unexpected {other:?}"),
                }
            }
        }
        let got: Vec<i64> = fibers.iter().map(|(_, _, d)| d.unwrap()).collect();
        assert_eq!(
            got,
            vec![1, 2, 3],
            "every fiber must finish with its own answer"
        );

        // And the SHORT fiber must have finished long before the long one —
        // the point of fairness is that a big job does not block a small one.
        assert!(
            rounds > 1,
            "the workloads should have taken multiple rounds"
        );
    }

    /// Anti-vacuity: with NO quantum the VM must never park. If `step`
    /// always yielded, the tests above would pass by doing nothing.
    #[test]
    fn without_a_quantum_the_vm_runs_to_completion_in_one_step() {
        let chunk = compile("(define (loop n) (if (= n 0) 7 (loop (- n 1)))) (loop 300)");
        let mut interp = Interpreter::new();
        crate::install_primitives(&mut interp);
        let mut vm = Vm::new(); // default budget has quantum: None
        match vm.step(chunk, &mut interp, &mut ()).expect("step") {
            Progress::Done(v) => assert!(matches!(v, Value::Int(7)), "got {v:?}"),
            Progress::Blocked => panic!("no primitive in this test parks"),
            Progress::Yielded => panic!("parked with no quantum set"),
        }
    }

    /// Anti-vacuity: preemption must not change the ANSWER. Same program,
    /// several quanta, one result.
    #[test]
    fn the_quantum_does_not_change_the_result() {
        let src = "(define (sum n acc) (if (= n 0) acc (sum (- n 1) (+ acc n)))) (sum 60 0)";
        let mut answers = Vec::new();
        for q in [None, Some(7), Some(50), Some(1000)] {
            let chunk = compile(src);
            let mut interp = Interpreter::new();
            crate::install_primitives(&mut interp);
            let mut vm = Vm::with_budget(Budget {
                quantum: q,
                ..Budget::default()
            });
            let v = loop {
                match vm.step(chunk.clone(), &mut interp, &mut ()).expect("step") {
                    Progress::Blocked => panic!("no primitive in this test parks"),
                    Progress::Yielded => {}
                    Progress::Done(v) => break v,
                }
            };
            answers.push(format!("{v:?}"));
        }
        assert!(
            answers.windows(2).all(|w| w[0] == w[1]),
            "the quantum changed the answer: {answers:?}"
        );
        assert_eq!(answers[0], "Int(1830)", "sum 1..60 should be 1830");
    }

    /// **Every quantum makes progress — including the boundary ones.**
    ///
    /// `charge` runs before the instruction it accounts for, so parking at
    /// `slice >= q` executed `q - 1` instructions per slice. At `q == 1` that
    /// is zero: the VM charged, parked, resumed, charged, parked, forever.
    /// Found from the scheduler side — three blue processes stayed `Runnable`
    /// through 500 rounds with an empty trace — not from here, because
    /// `the_quantum_does_not_change_the_result` samples 7, 50 and 1000 and the
    /// bug lives only at 1 and 0.
    ///
    /// A corpus is only as strong as what is in it, so this one is a *range*
    /// rather than a sample, and it starts at the value the field can actually
    /// hold rather than at the smallest anyone thought to write.
    ///
    /// The step cap is load-bearing: without it the failure mode under test is
    /// an infinite loop, which hangs a suite rather than failing it.
    #[test]
    fn every_quantum_makes_progress() {
        // 30 recursive calls; a few hundred instructions. A quantum of 1 needs
        // one step per instruction, so the cap is generous for a working VM
        // and unreachable for a starving one.
        let src = "(define (sum n acc) (if (= n 0) acc (sum (- n 1) (+ acc n)))) (sum 30 0)";
        const CAP: usize = 100_000;

        for q in 0..=8usize {
            let chunk = compile(src);
            let mut interp = Interpreter::new();
            crate::install_primitives(&mut interp);
            let mut vm = Vm::with_budget(Budget {
                quantum: Some(q),
                ..Budget::default()
            });

            let mut steps = 0usize;
            let answer = loop {
                steps += 1;
                assert!(
                    steps <= CAP,
                    "quantum {q} made no progress in {CAP} steps — a slice that \
                     executes zero instructions is a livelock, not a small slice"
                );
                match vm.step(chunk.clone(), &mut interp, &mut ()).expect("step") {
                    Progress::Blocked => panic!("no primitive in this test parks"),
                    Progress::Yielded => {}
                    Progress::Done(v) => break v,
                }
            };
            assert!(
                matches!(answer, Value::Int(465)),
                "quantum {q} gave {answer:?}, not sum 1..30"
            );
        }
    }

    /// And the smallest quantum really does preempt — otherwise
    /// `every_quantum_makes_progress` could be satisfied by ignoring the
    /// quantum entirely, which is the other way to make the livelock go away
    /// and the wrong one.
    #[test]
    fn a_quantum_of_one_still_preempts() {
        let chunk =
            compile("(define (sum n acc) (if (= n 0) acc (sum (- n 1) (+ acc n)))) (sum 30 0)");
        let mut interp = Interpreter::new();
        crate::install_primitives(&mut interp);
        let mut vm = Vm::with_budget(Budget {
            quantum: Some(1),
            ..Budget::default()
        });

        let mut parks = 0usize;
        loop {
            match vm.step(chunk.clone(), &mut interp, &mut ()).expect("step") {
                Progress::Yielded => parks += 1,
                Progress::Blocked => panic!("no primitive in this test parks"),
                Progress::Done(_) => break,
            }
            assert!(parks < 100_000, "livelock");
        }
        assert!(
            parks > 50,
            "a 1-instruction quantum must park constantly, got {parks} parks"
        );
    }
}
