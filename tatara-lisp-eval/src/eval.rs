//! Core evaluator.
//!
//! Threads a mutable `Env` and the immutable `FnRegistry<H>` through
//! recursive eval. Special forms are dispatched by head symbol before
//! function application. Closures capture a snapshot of the current env
//! at lambda creation; native functions live in the registry and are
//! referred to in values by name.

use std::sync::Arc;

use tatara_lisp::{Atom, MacroDef, MacroParams, Span, Spanned, SpannedExpander, SpannedForm};

use crate::code::{spanned_to_value, value_to_spanned};
use crate::env::{Env, Seal};
use crate::error::{EvalError, Result};
use crate::ffi::{
    Arity, Caller, FnEntry, FnImpl, FnRegistry, FromValue, HigherOrderCallable, IntoValue,
    NativeCallable, OwnedCallable,
};
use crate::module::{Loader, Module, ModuleError, ModuleRegistry, NoLoader};
use crate::special::SpecialForm;
use crate::value::{Closure, ErrorObj, NativeFn, Value};

/// An embedded tatara-lisp evaluator, parameterized over the host context
/// `H` that registered functions read/write.
/// Default macro rewrite-chain ceiling.
///
/// Chosen to be far above any hand-written macro chain and far below the
/// ~4–5 k Rust frames where the old unbounded expander aborted, so the typed
/// error is what an author sees rather than a SIGABRT. Raise it with
/// [`Interpreter::set_macro_expansion_limit`] for a generator that genuinely
/// chains further.
pub const DEFAULT_MACRO_EXPANSION_LIMIT: usize = 256;

/// Which of the three arbiters claims a head symbol. See
/// [`Interpreter::resolve_head`] — they are consulted in this order, and the
/// first match wins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HeadBinding {
    /// A `match` arm in the evaluator. Appears in no environment, so an
    /// environment lookup cannot see it.
    SpecialForm,
    /// Registered on the expander; rewrites the form before evaluation, which
    /// is why a macro beats a same-named primitive.
    Macro,
    /// An ordinary binding — a native fn, a closure, or a value.
    Value,
}

pub struct Interpreter<H> {
    pub(crate) registry: FnRegistry<H>,
    pub(crate) globals: Env,
    /// Span-preserving macro expander. Top-level `defmacro`,
    /// `defpoint-template`, and `defcheck` forms register here; macro calls
    /// in subsequent forms are rewritten before evaluation. Persisted across
    /// `eval_program` calls so REPL sessions accumulate macros naturally.
    pub(crate) expander: SpannedExpander,
    /// Module table — populated as `(require ...)` loads files. Shared
    /// across all `Interpreter`s that share a registry (cloning an
    /// `Interpreter` for sub-eval reuses the same registry).
    pub(crate) modules: ModuleRegistry,
    /// Source loader for `(require ...)`. Embedders inject filesystem
    /// access here; the default `NoLoader` rejects every require.
    pub(crate) loader: Arc<dyn Loader>,
    /// Maximum macro REWRITE steps in one expansion chain.
    ///
    /// See `expand_at_depth`. Configurable because the honest ceiling is
    /// domain-dependent — a code generator legitimately chains further than a
    /// hand-written program — but never absent: an unbounded expander aborts
    /// the process instead of failing the compilation.
    pub(crate) macro_expansion_limit: usize,
    /// Path of the module currently being evaluated. `(provide ...)`
    /// adds names to whichever module owns this path. Top-level eval
    /// (not inside any `(require)`) uses an empty path which means
    /// "no current module" — `provide` errors there.
    pub(crate) current_module: Option<Arc<str>>,
    /// Run when this interpreter is dropped, before its frames are released
    /// ([`Self::on_release`]). Never inherited by a fork.
    release_hooks: Vec<Box<dyn Fn() + Send + Sync>>,
    began: u64,
}

/// A dead interpreter frees the frames it owns.
///
/// Without this, every top-level `(define (f …) …)` it ever evaluated stays
/// resident for the life of the process: the frame owns the closure, the
/// closure owns its captured `Env`, and that `Env` owns the frame. See
/// [`Env::release_own_frames`] for the ring, the write-floor argument that
/// scopes the release, and the exclusivity proof that guards it.
///
/// # Why `Interpreter` and not `Env`
///
/// Because `Env` is `Clone`, and cloning it is not a bookkeeping detail — it
/// is how the language works. `sf_define`, `sf_lambda` and `sf_delay` each
/// clone the env into a value that is expected to keep working, and
/// `eval_require` clones and swaps the whole globals env twice per module
/// load. A `Drop` on `Env` would fire on every one of those, on environments
/// that are live by construction, and would pay the exclusivity walk each
/// time — on the hottest path in the evaluator. The guard would refuse most of
/// those releases, but "usually refuses" is not where a destructor belongs.
///
/// `Interpreter` is the ownership unit instead: it holds `globals` by value,
/// it is not `Clone`, and one of them is exactly what a test body or a
/// supervised process incarnation *is*. It dies once, so the walk is paid
/// once.
impl<H> Drop for Interpreter<H> {
    fn drop(&mut self) {
        for hook in self.release_hooks.drain(..) {
            hook();
        }
        crate::closed::settle_all(self.began);
        self.globals.release_own_frames();
        crate::closed::settle_all(self.began);
    }
}

impl<H: 'static> Interpreter<H> {
    pub fn new() -> Self {
        Self {
            registry: FnRegistry::new(),
            globals: Env::new(),
            expander: SpannedExpander::new(),
            modules: ModuleRegistry::new(),
            loader: Arc::new(NoLoader),
            macro_expansion_limit: DEFAULT_MACRO_EXPANSION_LIMIT,
            current_module: None,
            release_hooks: Vec::new(),
            began: crate::closed::mark(),
        }
    }

    /// Derive a child interpreter that **shares** this one's already-evaluated
    /// globals instead of rebuilding them.
    ///
    /// Building an interpreter is dominated by *evaluating* the Lisp standard
    /// library, not by registering the Rust primitives: measured at 945µs per
    /// `install_full_stdlib_with`, which is essentially the entire cost of
    /// running one short program. Any embedder that needs many isolated
    /// interpreters — a test runner giving each test a clean slate, a
    /// supervisor giving each process private state — pays that once per child
    /// for a result that is identical every time.
    ///
    /// `fork` pays it once. The child gets:
    ///
    /// - **every global, readable.** Frames are `Arc`-shared, so the stdlib is
    ///   not copied at all.
    /// - **a private frame for its own `define`s.** They land above the shared
    ///   frames, so the parent and every sibling are blind to them.
    /// - **no write path to the shared frames.** They sit below the child's
    ///   write floor, so a `set!` reaching for a parent binding raises
    ///   `SetSealed` instead of mutating state another child can observe.
    ///
    /// That last property is why this is a fork and not a clone: `Env::set`
    /// takes `&self` and writes *through* the `Arc`, so a plain clone would
    /// share globals in the mutable direction too, and one child could edit
    /// another's stdlib.
    ///
    /// # What is deliberately still shared
    ///
    /// The module registry, so a `(require ...)` resolved by one child is not
    /// re-read by the next. Modules are immutable once loaded; this is a cache,
    /// not shared program state.
    ///
    /// # What a fork is not
    ///
    /// It is not a snapshot. The shared frames stay live: a `define` the
    /// *parent* runs after forking is visible to children already forked,
    /// because they hold the same frame. Fork children, then stop defining in
    /// the parent.
    pub fn fork(&self) -> Self {
        Self {
            registry: self.registry.clone(),
            globals: self.globals.sealed_below_top(Seal::Fork),
            expander: self.expander.clone(),
            modules: self.modules.clone(),
            loader: Arc::clone(&self.loader),
            macro_expansion_limit: self.macro_expansion_limit,
            current_module: self.current_module.clone(),
            release_hooks: Vec::new(),
            began: crate::closed::mark(),
        }
    }

    pub fn end(self) {
        crate::closed::settle_all(self.began);
        self.globals.clear_own_frames();
    }

    /// Run `hook` when this interpreter is dropped, before its frames are
    /// released.
    ///
    /// Release frees a frame only when it can prove nothing outside reaches
    /// it, and a closure held inside a [`Value::Foreign`] container is a
    /// handle that proof cannot see. A host that keeps closures in such a
    /// container (a dispatch table, a memo table) registers a hook that
    /// empties it, so the closure, its captured frames and the container
    /// itself are freed with the interpreter instead of holding each other
    /// alive. A hook must empty only what this interpreter owns: a fork does
    /// not inherit it, and a fork that shares a container keeps it alive.
    pub fn on_release(&mut self, hook: impl Fn() + Send + Sync + 'static) {
        self.release_hooks.push(Box::new(hook));
    }

    /// Replace the source loader. Required for `(require ...)` to do
    /// anything useful — the default `NoLoader` rejects every require.
    pub fn set_loader(&mut self, loader: Arc<dyn Loader>) {
        self.loader = loader;
    }

    /// Borrow the module registry. Useful for tests + inspection.
    pub fn modules(&self) -> &ModuleRegistry {
        &self.modules
    }

    /// Vouch that the function registered under `name` answers as an
    /// operator kind does on two Ints or two Floats, so the VM runs a call of
    /// it on such a pair in place. `name` is `equal?` or `not=` (answering
    /// `a == b` and `a != b`) or one of the core operators. Registering the
    /// name again withdraws the vouch, since only the adopted function runs
    /// in place. `false` when `name` is not an operator kind or has no
    /// function.
    pub fn adopt_operator(&mut self, name: &str) -> bool {
        crate::vm::op::Arith::of(name).is_some_and(|kind| self.registry.adopt_operator(kind))
    }

    /// Register a native Rust function, exposing it to Lisp code under
    /// `name`. Re-registering the same name overwrites the prior entry
    /// (last-write-wins) and leaves the global binding intact.
    pub fn register_fn<F>(&mut self, name: impl Into<Arc<str>>, arity: Arity, callable: F)
    where
        F: NativeCallable<H>,
    {
        let name = name.into();
        self.registry.insert(FnEntry {
            name: name.clone(),
            arity,
            callable: FnImpl::Native(Arc::new(callable)),
        });
        crate::words::after_register(self, &name);
        self.globals.define(
            name.clone(),
            Value::NativeFn(Arc::new(NativeFn { name, arity })),
        );
    }

    /// Register a native Rust function that receives its arguments **by
    /// value** — the parallel path to [`Self::register_fn`], with the same
    /// overwrite semantics.
    ///
    /// The difference is the whole point and it is one word:
    /// [`crate::ffi::NativeCallable`] gets `&[Value]`,
    /// [`crate::ffi::OwnedCallable`] gets `Vec<Value>`. A borrowed argument is
    /// a second live reference to its payload, so `Arc::get_mut` inside a
    /// primitive *cannot* succeed and every copy-on-write update copies
    /// unconditionally. An owned argument may be the only reference to its
    /// payload, in which case the primitive can update that payload in place —
    /// unobservably, because nobody else holds it.
    ///
    /// Use it for a primitive that **builds a new heap value out of an
    /// argument's heap value** (`hash-map-set`, `hash-map-remove`,
    /// `hash-map-merge`). A primitive that only reads its arguments gains
    /// nothing; leave it on `register_fn`, where the borrow says so.
    ///
    /// The uniqueness is a run-time reading, never a static promise: the same
    /// primitive copies when the argument is shared and mutates when it is
    /// not, so no program changes meaning either way. See
    /// [`crate::value::Value::is_unique`] for the query, and
    /// `crate::map::map_cow` for the one place the decision is made.
    pub fn register_owned_fn<F>(&mut self, name: impl Into<Arc<str>>, arity: Arity, callable: F)
    where
        F: crate::ffi::OwnedCallable<H>,
    {
        let name = name.into();
        self.registry.insert(FnEntry {
            name: name.clone(),
            arity,
            callable: FnImpl::Owned(Arc::new(callable)),
        });
        crate::words::after_register(self, &name);
        self.globals.define(
            name.clone(),
            Value::NativeFn(Arc::new(NativeFn { name, arity })),
        );
    }

    /// Register a higher-order Rust primitive — receives a `Caller` so it
    /// can invoke `Value::Closure` / `Value::NativeFn` arguments back into
    /// the eval loop. Used for `map`, `filter`, `fold`, `apply`,
    /// `for-each`, etc. Same overwrite semantics as `register_fn`.
    pub fn register_higher_order_fn<F>(
        &mut self,
        name: impl Into<Arc<str>>,
        arity: Arity,
        callable: F,
    ) where
        F: HigherOrderCallable<H>,
    {
        let name = name.into();
        self.registry.insert(FnEntry {
            name: name.clone(),
            arity,
            callable: FnImpl::Higher(Arc::new(callable)),
        });
        crate::words::after_register(self, &name);
        self.globals.define(
            name.clone(),
            Value::NativeFn(Arc::new(NativeFn { name, arity })),
        );
    }

    /// Register a primitive that may have to **wait**.
    ///
    /// Two phases: `ready(&[Value], &H) -> bool` decides against an
    /// immutable host, and `call(&[Value], &mut H, Span)` does the work only
    /// once ready said yes. The immutable borrow in `ready` is the point —
    /// see [`crate::ffi::AwaitableCallable`]: it makes consume-then-wait a
    /// compile error rather than a documented hazard.
    ///
    /// Under `Vm::step`/`resume` a not-ready call parks the process. Under
    /// `Vm::run`, which has no scheduler, it is `VmError::Deadlocked`.
    ///
    /// # Consume-then-wait does not typecheck
    ///
    /// This is the reason the form is split, so it is *asserted*, not
    /// described. The body below is the natural shape of a selective
    /// `receive` — take a message, find it does not match, wait — which is
    /// precisely the message-losing bug a one-phase parking contract cannot
    /// prevent. `ready` holds `&H`, so it is rejected at compile time:
    ///
    /// ```compile_fail
    /// use tatara_lisp_eval::{ffi::Arity, Interpreter, Value};
    /// #[derive(Default)]
    /// struct Mail { queue: std::collections::VecDeque<i64> }
    /// let mut interp: Interpreter<Mail> = Interpreter::new();
    /// interp.register_awaitable_fn(
    ///     "selective-take",
    ///     Arity::Exact(0),
    ///     // E0596: cannot borrow `mail.queue` as mutable.
    ///     |_args: &[Value], mail: &Mail| mail.queue.pop_front().is_some(),
    ///     |_args: &[Value], _mail: &mut Mail, _span| Ok(Value::Nil),
    /// );
    /// ```
    ///
    /// The permitted shape reads the queue and leaves it alone:
    ///
    /// ```
    /// use tatara_lisp_eval::{ffi::Arity, Interpreter, Value};
    /// #[derive(Default)]
    /// struct Mail { queue: std::collections::VecDeque<i64> }
    /// let mut interp: Interpreter<Mail> = Interpreter::new();
    /// interp.register_awaitable_fn(
    ///     "take",
    ///     Arity::Exact(0),
    ///     |_args: &[Value], mail: &Mail| !mail.queue.is_empty(),
    ///     |_args: &[Value], mail: &mut Mail, _span| {
    ///         Ok(Value::Int(mail.queue.pop_front().expect("ready said yes")))
    ///     },
    /// );
    /// ```
    pub fn register_awaitable_fn<R, C>(
        &mut self,
        name: impl Into<Arc<str>>,
        arity: Arity,
        ready: R,
        call: C,
    ) where
        R: Fn(&[Value], &H) -> bool + Send + Sync + 'static,
        C: Fn(&[Value], &mut H, Span) -> Result<Value> + Send + Sync + 'static,
    {
        let name = name.into();
        self.registry.insert(FnEntry {
            name: name.clone(),
            arity,
            callable: FnImpl::Awaitable(Arc::new(crate::ffi::Awaitable { ready, call })),
        });
        crate::words::after_register(self, &name);
        self.globals.define(
            name.clone(),
            Value::NativeFn(Arc::new(NativeFn { name, arity })),
        );
    }

    /// Raise or lower the macro rewrite-chain ceiling.
    ///
    /// There is no way to remove it. An unbounded expander does not fail the
    /// compilation, it aborts the process.
    /// Evaluate under the host's interrupt `flag`: once it is set (from any
    /// thread), the next evaluation step of this program returns
    /// [`EvalError::Halted`], which no `catch` intercepts, so the program
    /// unwinds through its normal error path and its thread is released. A
    /// host with a wall-clock budget sets the flag when the budget runs out.
    pub fn set_interrupt(&mut self, flag: Arc<std::sync::atomic::AtomicBool>) {
        self.registry.halt = flag;
    }

    /// Move a parameter out of its frame at its last read, so a copy-on-write
    /// primitive outside tail position can update it in place (`crate::reuse`).
    /// Off by default; no program changes meaning either way.
    pub fn set_early_reuse(&mut self, on: bool) {
        self.registry.early_reuse = on;
    }

    /// The flag this interpreter halts on (see [`Self::set_interrupt`]).
    #[must_use]
    pub fn interrupt(&self) -> Arc<std::sync::atomic::AtomicBool> {
        Arc::clone(&self.registry.halt)
    }

    pub fn set_macro_expansion_limit(&mut self, limit: usize) {
        self.macro_expansion_limit = limit;
    }

    /// Run under `budget` from here on, with nothing spent.
    ///
    /// The tree-walker honours two of its three dimensions: `max_depth`
    /// bounds nested (non-tail) closure calls and `fuel` bounds evaluation
    /// steps, each refused as a catchable [`EvalError::BudgetExceeded`] naming
    /// the limit and the innermost named function. Both are BOUNDS: raising
    /// one changes no terminating program's value, only whether a runaway is
    /// refused. `quantum` is the VM's scheduling slice, and the tree-walker
    /// has no parked continuation to resume, so a budget carrying one is
    /// refused rather than silently run without it.
    ///
    /// The default, [`Budget::tree_walker_default`], bounds depth only. A
    /// [`Self::fork`] inherits the budget and starts with nothing spent.
    /// [`Self::eval_program_vm`] runs under the same budget, and the VM
    /// refuses with the same error and the same `catch` semantics, so one
    /// program has one budget whichever executor runs it.
    ///
    /// [`Budget::tree_walker_default`]: crate::vm::Budget::tree_walker_default
    pub fn set_budget(&mut self, budget: crate::vm::Budget) -> Result<()> {
        if budget.quantum.is_some() {
            return Err(EvalError::NotImplemented(
                "a budget quantum on the tree-walker (it cannot park; use the VM)",
            ));
        }
        self.registry.meter = crate::ffi::Meter::new(budget);
        Ok(())
    }

    /// The budget this interpreter runs under.
    #[must_use]
    pub fn budget(&self) -> crate::vm::Budget {
        self.registry.meter.budget
    }

    /// Whether the VM runs groups of instructions as one. On by default; off,
    /// it runs every instruction by itself. Both give the same values, the
    /// same errors and the same count of instructions.
    ///
    /// ```
    /// use tatara_lisp_eval::{install_full_stdlib_with, read_spanned, Interpreter, Value};
    /// let run = |fused| {
    ///     let mut i: Interpreter<()> = Interpreter::new();
    ///     install_full_stdlib_with(&mut i, &mut ());
    ///     i.set_fused(fused);
    ///     let src = "(define (f n) (if (< n 2) n (+ (f (- n 1)) (f (- n 2))))) (f 12)";
    ///     i.eval_program_vm(&read_spanned(src).unwrap(), &mut ()).unwrap()
    /// };
    /// assert!(matches!((run(true), run(false)), (Value::Int(144), Value::Int(144))));
    /// ```
    pub fn set_fused(&mut self, fused: bool) {
        self.registry.fused = fused;
    }

    /// Evaluation steps spent since the budget was last set — counted whether
    /// or not fuel is bounded, so a host can size a bound from a real run.
    #[must_use]
    pub fn steps_spent(&self) -> usize {
        self.registry.meter.spent()
    }

    /// Watch every closure activation from here on, or stop with `None`.
    /// A [`Self::fork`] taken afterwards is watched by the same observer.
    /// See [`crate::observe`].
    pub fn set_call_observer(&mut self, observer: Option<Arc<dyn crate::observe::CallObserver>>) {
        self.registry.observer = observer;
    }

    /// The activations the last uncaught error unwound through, innermost
    /// first, and nothing after it is taken. Each top-level form starts with
    /// an empty trace, and a `try` that catches an error empties it.
    pub fn take_trace(&self) -> crate::observe::Trace {
        self.registry.unwind.take()
    }

    /// Evaluate a single already-read spanned form in this interpreter's
    /// global environment. Macro expansion runs first if any macros are
    /// registered. Bare `eval_spanned` does NOT register top-level
    /// `defmacro` — `eval_top_form` is the entry point for that.
    pub fn eval_spanned(&mut self, form: &Spanned, host: &mut H) -> Result<Value> {
        self.registry.unwind.clear();
        let expanded = self.fully_expand(form, host)?;
        eval_in(
            &mut self.globals,
            &self.registry,
            &self.expander,
            &expanded,
            host,
        )
    }

    /// Evaluate a slice of forms in order, returning the last result.
    ///
    /// Top-level `defmacro` / `defpoint-template` / `defcheck` forms register
    /// into the persistent expander and yield `Value::Nil`. All other forms
    /// are fully expanded (recursively rewriting macro calls anywhere
    /// in the form tree, with each macro body run through the live
    /// evaluator at expansion time) before being evaluated. This is the
    /// canonical entry point for running a tatara-lisp program — REPL,
    /// embedded host, batch script.
    ///
    /// Empty input returns `Value::Nil`.
    pub fn eval_program(&mut self, forms: &[Spanned], host: &mut H) -> Result<Value> {
        let mut last = Value::Nil;
        for form in forms {
            last = self.eval_top_form(form, host)?;
        }
        Ok(last)
    }

    /// Evaluate one top-level form: register macros, handle module-
    /// system forms (`provide` / `require`), expand, then eval.
    /// Public so embedders that drive the read-eval loop themselves
    /// (REPL, hot-reload watchers) can preserve top-level semantics
    /// without re-implementing the registration handshake.
    pub fn eval_top_form(&mut self, form: &Spanned, host: &mut H) -> Result<Value> {
        self.registry.unwind.clear();
        if self.expander.try_register_macro(form)? {
            return Ok(Value::Nil);
        }
        // Handle module-system forms BEFORE general expansion. They
        // need `&mut self` access (loader, module registry, current
        // module) which the generic eval dispatch can't carry.
        if let Some(head) = head_symbol(form) {
            match head {
                "provide" => return self.eval_provide(form, host),
                "require" => return self.eval_require(form, host),
                _ => {}
            }
        }
        let expanded = self.fully_expand(form, host)?;
        eval_in(
            &mut self.globals,
            &self.registry,
            &self.expander,
            &expanded,
            host,
        )
    }

    /// Top-level `(provide name1 name2 ...)`. Adds each name to the
    /// current module's export set. Errors if not currently inside a
    /// module load (i.e. running at the embedder's top level).
    fn eval_provide(&mut self, form: &Spanned, _host: &mut H) -> Result<Value> {
        let items = form.as_list().unwrap_or(&[]);
        let span = form.span;
        let Some(current) = self.current_module.clone() else {
            return Err(EvalError::bad_form(
                "provide",
                "`provide` only valid at module top level — embedder evaluating top-level code has no current module",
                span,
            ));
        };
        // Collect names to export.
        let mut names: Vec<Arc<str>> = Vec::with_capacity(items.len().saturating_sub(1));
        for item in &items[1..] {
            let name = item.as_symbol().ok_or_else(|| {
                EvalError::bad_form(
                    "provide",
                    "expected symbol — every arg must name a binding to export",
                    item.span,
                )
            })?;
            names.push(Arc::<str>::from(name));
        }
        // Append to the partially-loaded module's export set. The
        // module is ALWAYS in the registry's "loading" stack at this
        // point — loaded into the table on finish_load. We append
        // exports via a dedicated registry method.
        {
            let mut g = self.modules.inner_lock();
            // The currently-loading module's exports are tracked in a
            // side staging map keyed by path; finalize_load merges
            // the staging into the Module before promoting.
            g.exports_staging
                .entry(current.to_string())
                .or_default()
                .extend(names.iter().cloned());
        }
        Ok(Value::Nil)
    }

    /// Top-level `(require "path" ...)`. Loads the file via the
    /// configured loader, evaluates its contents in a fresh module
    /// context, then imports its exports into the calling env.
    ///
    /// Forms supported:
    ///   (require "path")              ; alias = path; binds path/name
    ///   (require "path" :as alias)    ; binds alias/name
    ///   (require "path" :refer (...)) ; binds bare names; alias also bound
    fn eval_require(&mut self, form: &Spanned, host: &mut H) -> Result<Value> {
        let items = form.as_list().unwrap_or(&[]);
        let span = form.span;
        if items.len() < 2 {
            return Err(EvalError::bad_form(
                "require",
                "expected (require \"path\" [:as alias] [:refer (...)])",
                span,
            ));
        }
        let path: Arc<str> = match items[1].as_string() {
            Some(s) => Arc::from(s),
            None => {
                return Err(EvalError::bad_form(
                    "require",
                    "first arg must be a string path",
                    items[1].span,
                ))
            }
        };

        // Parse optional :as alias / :refer (names) trailing kwargs.
        let mut alias: Option<Arc<str>> = None;
        let mut refer: Option<Vec<Arc<str>>> = None;
        let mut i = 2usize;
        while i < items.len() {
            let kw = items[i].as_keyword().ok_or_else(|| {
                EvalError::bad_form(
                    "require",
                    "expected keyword (:as / :refer) after path",
                    items[i].span,
                )
            })?;
            let val = items.get(i + 1).ok_or_else(|| {
                EvalError::bad_form("require", "keyword without value", items[i].span)
            })?;
            match kw {
                "as" => {
                    alias = Some(Arc::from(val.as_symbol().ok_or_else(|| {
                        EvalError::bad_form("require", ":as needs a symbol alias", val.span)
                    })?));
                }
                "refer" => {
                    let names_list = val.as_list().ok_or_else(|| {
                        EvalError::bad_form(
                            "require",
                            ":refer needs a parenthesized list of symbols",
                            val.span,
                        )
                    })?;
                    let mut names = Vec::with_capacity(names_list.len());
                    for n in names_list {
                        names.push(Arc::<str>::from(n.as_symbol().ok_or_else(|| {
                            EvalError::bad_form(
                                "require",
                                ":refer list must contain symbols only",
                                n.span,
                            )
                        })?));
                    }
                    refer = Some(names);
                }
                other => {
                    return Err(EvalError::bad_form(
                        "require",
                        format!("unknown require option :{other}"),
                        items[i].span,
                    ));
                }
            }
            i += 2;
        }

        // Load + evaluate the module if it's not already cached.
        if !self.modules.has(&path) {
            self.load_module(&path, span, host)?;
        }
        let module = self.modules.get(&path).ok_or_else(|| {
            EvalError::native_fn("require", "module disappeared after load", span)
        })?;

        // Import bindings into the calling env.
        let chosen_alias = alias.unwrap_or_else(|| path.clone());
        for name in &module.exports {
            let value = module.bindings.get(name).cloned().unwrap_or(Value::Nil);
            let qualified: Arc<str> = Arc::from(format!("{chosen_alias}/{name}"));
            self.globals.define(qualified, value);
        }
        if let Some(names) = refer {
            for name in names {
                if let Some(value) = module.bindings.get(&name) {
                    if module.exports.contains(&name) {
                        self.globals.define(name.clone(), value.clone());
                    } else {
                        return Err(EvalError::User {
                            value: error_value(
                                "not-exported",
                                &format!("{path} does not export {name}"),
                            ),
                            at: span,
                        });
                    }
                } else {
                    return Err(EvalError::User {
                        value: error_value(
                            "not-defined",
                            &format!("{path} does not define {name}"),
                        ),
                        at: span,
                    });
                }
            }
        }
        Ok(Value::Nil)
    }

    /// Drive the load of a single module: read source via loader,
    /// register on the load stack (cycle detect), evaluate every form
    /// against a fresh global env owned by THIS interpreter (so the
    /// module sees the same primitives + macros), capture the bindings
    /// that ended up in `globals` after eval, and finalize.
    fn load_module(&mut self, path: &str, span: Span, host: &mut H) -> Result<()> {
        // Cycle detect.
        self.modules
            .begin_load(path)
            .map_err(|e| module_error_to_eval(e, span))?;

        // Read source.
        let source = match self.loader.load(path) {
            Ok(s) => s,
            Err(e) => {
                self.modules.abort_load(path);
                return Err(module_error_to_eval(e, span));
            }
        };

        // Parse.
        let forms = match tatara_lisp::read_spanned(&source) {
            Ok(f) => f,
            Err(e) => {
                self.modules.abort_load(path);
                return Err(EvalError::Reader(e));
            }
        };

        // Save + swap module-context state. We isolate the module's
        // bindings by snapshotting the globals env, evaluating into a
        // FRESH env that inherits the host primitives, then restoring.
        let saved_globals = std::mem::replace(&mut self.globals, Env::new());
        // Re-install primitives into the fresh env: every NativeFn
        // binding from the saved env is copied (the registry behind
        // them is unchanged).
        for (name, value) in saved_globals.iter_top_level() {
            // Only carry NativeFn / Closure bindings forward — these
            // are the primitive surface. The module's user-defined
            // values get isolated.
            if matches!(value, Value::NativeFn(_) | Value::Closure(_)) {
                self.globals.define(name.clone(), value.clone());
            }
        }
        let saved_current = self.current_module.replace(Arc::from(path));

        // Evaluate every form. On error, restore + propagate.
        let mut eval_err: Option<EvalError> = None;
        for f in &forms {
            // Re-enter eval_top_form so nested defmacro / require
            // works recursively. (defmacro inside a module is fine;
            // require chains are how libraries depend on each other.)
            if let Err(e) = self.eval_top_form(f, host) {
                eval_err = Some(e);
                break;
            }
        }

        // Snapshot module's bindings + exports BEFORE restoring globals.
        let module_globals = std::mem::replace(&mut self.globals, saved_globals);
        self.current_module = saved_current;

        if let Some(e) = eval_err {
            self.modules.abort_load(path);
            return Err(e);
        }

        // Build the Module from the captured env's top-level bindings
        // + the staged export set.
        let mut module = Module::new(path);
        for (name, value) in module_globals.iter_top_level() {
            // Skip primitives that we re-inherited. We want only the
            // module's OWN definitions.
            if !matches!(value, Value::NativeFn(_)) {
                module.define(name.clone(), value.clone());
            }
        }
        // Apply staged exports.
        let staged = {
            let mut g = self.modules.inner_lock();
            g.exports_staging.remove(path).unwrap_or_default()
        };
        for n in staged {
            module.add_export(n);
        }
        self.modules.finish_load(module);
        Ok(())
    }

    /// Fully expand a form: walk the tree; whenever the head of a list
    /// is a registered macro, evaluate the macro body (a regular Lisp
    /// program) at expansion time, convert the resulting Value back to
    /// a Spanned tree, and recurse — the expansion may itself contain
    /// further macro calls.
    ///
    /// This is the CL/Racket macro model: the macro body has full access
    /// to every primitive and library function, can compute over its
    /// argument source forms (which arrive as Lisp data structures —
    /// lists of symbols, etc.), and produces code as data.
    pub fn fully_expand(&mut self, form: &Spanned, host: &mut H) -> Result<Spanned> {
        // Fast path: no macros registered — nothing to expand.
        if self.expander.is_empty() {
            return Ok(form.clone());
        }
        self.expand_recursive(form, host)
    }

    fn expand_recursive(&mut self, form: &Spanned, host: &mut H) -> Result<Spanned> {
        self.expand_at_depth(form, host, 0)
    }

    /// Expand with a bounded number of *rewrite* steps.
    ///
    /// ## Why this is bounded, and why the bound counts rewrites
    ///
    /// Expansion used to recurse without a limit, so a macro whose expansion
    /// mentions itself — `(defmacro forever (x) `(forever ,x))` — recursed
    /// until the **Rust** stack gave out: `fatal runtime error: stack
    /// overflow, aborting`. Uncatchable, and at *build* time, so a runaway
    /// macro took the compiler down rather than failing the compilation.
    ///
    /// The counter increments on a macro REWRITE, not on structural descent.
    /// Descending into a deeply-nested but finite form is legitimate work and
    /// terminates on its own; a rewrite chain is the only part that can be
    /// unbounded, because each rewrite can produce another macro call. Bounding
    /// descent instead would reject large honest programs while still allowing
    /// a two-macro cycle to run forever.
    fn expand_at_depth(&mut self, form: &Spanned, host: &mut H, depth: usize) -> Result<Spanned> {
        match &form.form {
            SpannedForm::List(items) if !items.is_empty() => {
                if let Some(head) = items[0].as_symbol() {
                    if self.expander.has(head) {
                        if depth >= self.macro_expansion_limit {
                            // Naming the macro is the point. "expansion limit
                            // exceeded" alone leaves the author searching;
                            // the macro that was rewriting is the one to look
                            // at.
                            return Err(EvalError::MacroExpansionLimit {
                                macro_name: head.into(),
                                limit: self.macro_expansion_limit,
                                at: form.span,
                            });
                        }
                        // Macro call. Expand by running the body, then
                        // recurse on the result (it may itself be a
                        // macro call or contain nested macro calls).
                        let expanded =
                            self.expand_macro_call(head, &items[1..], form.span, host)?;
                        return self.expand_at_depth(&expanded, host, depth + 1);
                    }
                }
                // Not a macro call — recurse into children to catch
                // nested macros. Structural descent does NOT charge the
                // budget; see the doc comment.
                let mut out = Vec::with_capacity(items.len());
                for child in items {
                    out.push(self.expand_at_depth(child, host, depth)?);
                }
                Ok(Spanned::new(form.span, SpannedForm::List(out)))
            }
            SpannedForm::Quote(_) => {
                // Inside a `'expr`, expr is data — don't expand inside.
                Ok(form.clone())
            }
            SpannedForm::Quasiquote(inner) => {
                // Inside a `\`expr`, only unquoted subforms get expanded.
                Ok(Spanned::new(
                    form.span,
                    SpannedForm::Quasiquote(Box::new(self.expand_inside_quasiquote(inner, host)?)),
                ))
            }
            // Atoms, Nil, bare Unquote/UnquoteSplice — pass through.
            _ => Ok(form.clone()),
        }
    }

    fn expand_inside_quasiquote(&mut self, form: &Spanned, host: &mut H) -> Result<Spanned> {
        expand_quasiquote_body(form, 0, &mut |inner| self.expand_recursive(inner, host))
    }

    /// Expand a single macro call: bind macro params to lowered Value
    /// representations of the source-form args, evaluate the body in
    /// the live interpreter, and lift the result Value back to Spanned.
    fn expand_macro_call(
        &mut self,
        macro_name: &str,
        args: &[Spanned],
        call_span: Span,
        host: &mut H,
    ) -> Result<Spanned> {
        // Take a clone of the def — we'll use it without holding the
        // expander borrow across an eval call.
        let def: MacroDef = self
            .expander
            .get_macro(macro_name)
            .cloned()
            .ok_or_else(|| {
                EvalError::native_fn(
                    Arc::<str>::from(macro_name),
                    "macro disappeared during expansion",
                    call_span,
                )
            })?;

        // Lift the body Sexp (which has no spans) to a Spanned tree
        // stamped with the call site. Errors inside the body will
        // appear at the macro call site — the right behavior for
        // user-facing diagnostics.
        let body_spanned = Spanned::from_sexp_at(&def.body, call_span);

        // Expand any macros INSIDE the body before evaluation. This is
        // what lets a macro use other macros (`dolist`, `when-let`,
        // helper macros from stdlib) in its expansion logic. Without
        // this pass, the body's eval would hit those forms as plain
        // function calls and fail.
        let body_expanded = self.fully_expand(&body_spanned, host)?;

        // Build the macro-time environment: capture globals, push a
        // frame for the macro params.
        // SEALED: the macro body reads every global and stdlib function,
        // and `define`s freely in its own frame — but a `set!` walking
        // outward into the interpreter's globals is refused rather than
        // silently mutating compile-time state. Without this, expansion is
        // not deterministic and no expansion memo is sound.
        let mut macro_env = self.globals.sealed_below_top(Seal::MacroExpansion);
        bind_macro_args(&mut macro_env, &def.name, &def.params, args, call_span)?;

        // Evaluate the body in the macro env using the live interpreter
        // — every primitive, every library fn is in scope.
        let result = eval_in(
            &mut macro_env,
            &self.registry,
            &self.expander,
            &body_expanded,
            host,
        )?;

        // Convert the resulting Value back to a Spanned form. Anything
        // that can't be lifted (closure, native fn, foreign) is a user
        // error in the macro.
        value_to_spanned(&result, call_span).map_err(|reason| {
            EvalError::native_fn(
                Arc::<str>::from(format!("macro {macro_name}")),
                reason,
                call_span,
            )
        })
    }

    /// Borrow the macro expander. Embedders may register macros directly
    /// (e.g. preloaded standard library) without reading them from source.
    pub fn expander(&self) -> &SpannedExpander {
        &self.expander
    }

    /// Mutable access to the expander — for preloading macros via
    /// `try_register_macro` from a separately-read form list, or clearing
    /// the registry.
    pub fn expander_mut(&mut self) -> &mut SpannedExpander {
        &mut self.expander
    }

    /// Look up a symbol in the global env.
    pub fn lookup_global(&self, name: &str) -> Option<Value> {
        self.globals.lookup(name)
    }

    /// Bind a value in the global env.
    pub fn define_global(&mut self, name: impl Into<Arc<str>>, value: Value) {
        self.globals.define(name, value);
    }

    /// Borrow the globals env. Used by the VM to snapshot at closure
    /// creation time.
    pub fn globals_snapshot(&self) -> &Env {
        &self.globals
    }

    /// What the head symbol of a form resolves to, **in the order the
    /// evaluator actually consults**.
    ///
    /// Exposed because that order is not obvious and getting it wrong is
    /// silent. There are three arbiters, not one:
    ///
    /// 1. a [`SpecialForm`] — a `match` arm, so it appears in no environment
    ///    and `globals_snapshot().lookup()` cannot see it;
    /// 2. a macro registered on the expander, which rewrites before evaluation;
    /// 3. a binding in the environment.
    ///
    /// A consumer checking "is this name already taken" by looking only at the
    /// environment misses the first two entirely. That is not hypothetical:
    /// blue lowered `assert e` to a name the stdlib bound *as a macro*, a
    /// macro beat the primitive, and every assertion in its test suite silently
    /// passed. Its gate then still could not see special forms, so `not`,
    /// `and`, `or`, `if` and `when` all read as unbound.
    ///
    /// Answering from a live interpreter rather than from a published list is
    /// deliberate: a list is a second copy of the truth and goes stale on the
    /// next installer that lands.
    #[must_use]
    pub fn resolve_head(&self, name: &str) -> Option<HeadBinding> {
        if SpecialForm::from_symbol(name).is_some() {
            Some(HeadBinding::SpecialForm)
        } else if self.expander.has(name) {
            Some(HeadBinding::Macro)
        } else if self.globals.lookup(name).is_some() {
            Some(HeadBinding::Value)
        } else {
            None
        }
    }

    /// Every head symbol a form in this interpreter could resolve to.
    ///
    /// The union across all three arbiters, read off this interpreter rather
    /// than declared, so it is exactly as current as the interpreter is. Build
    /// one with [`crate::install_full_stdlib_with`] and this is the full
    /// reserved surface.
    #[must_use]
    pub fn reserved_head_names(&self) -> std::collections::BTreeSet<Arc<str>> {
        let mut out: std::collections::BTreeSet<Arc<str>> = SpecialForm::ALL
            .iter()
            .map(|sf| Arc::from(sf.symbol()))
            .collect();
        out.extend(
            self.expander
                .macro_names()
                .map(Arc::from)
                .collect::<Vec<Arc<str>>>(),
        );
        out.extend(self.globals.iter_top_level().into_iter().map(|(n, _)| n));
        out
    }

    /// Could applying `callee` return the park sentinel?
    ///
    /// The VM has to keep a copy of a call's arguments when the answer is
    /// yes, so it can rebuild the operand stack for the retry. That copy is
    /// exactly what makes every argument look shared, so the VM asks before
    /// paying rather than paying always.
    ///
    /// Conservative in the safe direction: everything answers `true` except a
    /// native fn registered through [`Self::register_owned_fn`], which has
    /// consumed its arguments by taking them and therefore cannot satisfy the
    /// park contract at all (see [`crate::ffi::FnImpl::may_park`]). A
    /// `Closure` answers `true` because its body may tail-call a parking
    /// primitive, and an unregistered or non-callable value answers `true`
    /// because it is about to become an error and the cost is irrelevant.
    pub(crate) fn callee_may_park(&self, callee: &Value) -> bool {
        match callee {
            Value::NativeFn(nfn) => self
                .registry
                .lookup(&nfn.name)
                .is_none_or(|entry| entry.callable.may_park()),
            _ => true,
        }
    }

    /// External entry point: apply a callable `Value` (closure or
    /// native fn) with `args`. Wraps the internal `apply_external` so
    /// the VM can dispatch to the tree-walker for non-VM callables.
    pub fn apply_external_value(
        &mut self,
        callee: &Value,
        args: Vec<Value>,
        host: &mut H,
        call_span: Span,
    ) -> Result<Value> {
        apply_external(
            callee,
            args,
            call_span,
            &self.registry,
            &self.expander,
            host,
        )
    }

    /// The register-then-expand handshake, once.
    ///
    /// A top-level `(defmacro …)` is a *registration*, not a form to run:
    /// `try_register_macro` stores it and the caller must not also compile it.
    /// Everything else is fully expanded. Getting that pair wrong is silent —
    /// forget the registration and every use of the macro compiles as a
    /// function call to an unbound name; forget to skip the registered form and
    /// the compiler sees a `defmacro` it has no opcode for.
    ///
    /// Spelling it out per call site is how it drifts, so the one spelling
    /// lives here. `eval_program_vm` is the first caller.
    ///
    /// **Strict and interleaved**, matching runtime semantics: a macro must be
    /// defined *before* the form that uses it, and the first expansion failure
    /// aborts. A *static* analyser wants neither — it registers every macro in
    /// the file up front and degrades to the unexpanded form on failure rather
    /// than refusing to analyse the file. That is
    /// [`crate::build_check::BuildExpander`], deliberately a separate policy.
    pub fn expand_program(&mut self, forms: &[Spanned], host: &mut H) -> Result<Vec<Spanned>> {
        let mut expanded: Vec<Spanned> = Vec::with_capacity(forms.len());
        for form in forms {
            if self.expander.try_register_macro(form)? {
                continue;
            }
            expanded.push(self.fully_expand(form, host)?);
        }
        Ok(expanded)
    }

    /// Compile + execute a parsed program through the bytecode VM.
    /// Top-level `defmacro` forms register into the persistent
    /// expander (same as `eval_program`); every other form is
    /// macro-expanded in place, then a fresh `Chunk` is compiled and
    /// run. This is the opt-in fast path; `eval_program` remains the
    /// authoritative tree-walker. Returns the value of the last form.
    pub fn eval_program_vm(&mut self, forms: &[Spanned], host: &mut H) -> Result<Value> {
        let expanded = self.expand_program(forms, host)?;
        let chunk = crate::vm::compile_program(&expanded).map_err(|e| match e {
            crate::vm::CompileError::Bad { at, message } => {
                EvalError::bad_form(Arc::<str>::from("vm:compile"), message, at)
            }
        })?;
        // The interpreter's budget, not the VM's own default: one program has
        // one budget whichever executor runs it (see `set_budget`).
        let mut vm = crate::vm::Vm::with_budget(self.budget());
        vm.run(&chunk, self, host)
            .map_err(crate::vm::VmError::into_eval)
    }

    // ── Typed registration helpers ──────────────────────────────────

    /// Register a 0-arity native fn with typed return value.
    pub fn register_typed0<R, F>(&mut self, name: impl Into<Arc<str>>, f: F)
    where
        R: IntoValue + 'static,
        F: Fn(&mut H) -> Result<R> + Send + Sync + 'static,
    {
        self.register_fn(
            name,
            Arity::Exact(0),
            move |_args: &[Value], host: &mut H, _sp| f(host).map(IntoValue::into_value),
        );
    }

    /// Register a 1-arity native fn with typed arg + return.
    pub fn register_typed1<A, R, F>(&mut self, name: impl Into<Arc<str>>, f: F)
    where
        A: FromValue + 'static,
        R: IntoValue + 'static,
        F: Fn(&mut H, A) -> Result<R> + Send + Sync + 'static,
    {
        self.register_fn(
            name,
            Arity::Exact(1),
            move |args: &[Value], host: &mut H, sp| {
                let a = A::from_value(&args[0], sp)?;
                f(host, a).map(IntoValue::into_value)
            },
        );
    }

    /// Register a 2-arity native fn with typed args + return.
    pub fn register_typed2<A, B, R, F>(&mut self, name: impl Into<Arc<str>>, f: F)
    where
        A: FromValue + 'static,
        B: FromValue + 'static,
        R: IntoValue + 'static,
        F: Fn(&mut H, A, B) -> Result<R> + Send + Sync + 'static,
    {
        self.register_fn(
            name,
            Arity::Exact(2),
            move |args: &[Value], host: &mut H, sp| {
                let a = A::from_value(&args[0], sp)?;
                let b = B::from_value(&args[1], sp)?;
                f(host, a, b).map(IntoValue::into_value)
            },
        );
    }

    /// Register a 3-arity native fn with typed args + return.
    pub fn register_typed3<A, B, C, R, F>(&mut self, name: impl Into<Arc<str>>, f: F)
    where
        A: FromValue + 'static,
        B: FromValue + 'static,
        C: FromValue + 'static,
        R: IntoValue + 'static,
        F: Fn(&mut H, A, B, C) -> Result<R> + Send + Sync + 'static,
    {
        self.register_fn(
            name,
            Arity::Exact(3),
            move |args: &[Value], host: &mut H, sp| {
                let a = A::from_value(&args[0], sp)?;
                let b = B::from_value(&args[1], sp)?;
                let c = C::from_value(&args[2], sp)?;
                f(host, a, b, c).map(IntoValue::into_value)
            },
        );
    }

    /// Register a 4-arity native fn with typed args + return.
    pub fn register_typed4<A, B, C, D, R, F>(&mut self, name: impl Into<Arc<str>>, f: F)
    where
        A: FromValue + 'static,
        B: FromValue + 'static,
        C: FromValue + 'static,
        D: FromValue + 'static,
        R: IntoValue + 'static,
        F: Fn(&mut H, A, B, C, D) -> Result<R> + Send + Sync + 'static,
    {
        self.register_fn(
            name,
            Arity::Exact(4),
            move |args: &[Value], host: &mut H, sp| {
                let a = A::from_value(&args[0], sp)?;
                let b = B::from_value(&args[1], sp)?;
                let c = C::from_value(&args[2], sp)?;
                let d = D::from_value(&args[3], sp)?;
                f(host, a, b, c, d).map(IntoValue::into_value)
            },
        );
    }
}

impl<H: 'static> Default for Interpreter<H> {
    fn default() -> Self {
        Self::new()
    }
}

// ── Core recursive evaluator ──────────────────────────────────────────

/// Evaluate `form` against `env`, resolving native fns via `registry`.
/// Mutates `env` for `define` / `set!` / body frame push+pop.
pub(crate) fn eval_in<H: 'static>(
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    form: &Spanned,
    host: &mut H,
) -> Result<Value> {
    registry.step(form.span)?;
    match &form.form {
        SpannedForm::Nil => Ok(Value::Nil),
        SpannedForm::Atom(a) => match a {
            Atom::Symbol(name) => match env.take_marked(form, name.as_str()) {
                Some(v) => Ok(v),
                None => eval_atom(a, form.span, env),
            },
            _ => eval_atom(a, form.span, env),
        },
        SpannedForm::Quote(inner) => Ok(quoted_value(inner)),
        SpannedForm::Quasiquote(inner) => quasiquote_eval(inner, env, registry, expander, host),
        SpannedForm::Unquote(_) | SpannedForm::UnquoteSplice(_) => Err(EvalError::bad_form(
            "unquote",
            "unquote outside of quasiquote",
            form.span,
        )),
        SpannedForm::List(items) => {
            if items.is_empty() {
                return Ok(Value::Nil);
            }
            // Head may be a special-form keyword, a symbol that resolves
            // to a callable, or an arbitrary expression that evaluates
            // to a callable.
            if let Some(head_sym) = items[0].as_symbol() {
                if let Some(sf) = SpecialForm::from_symbol(head_sym) {
                    return eval_special(sf, items, form.span, env, registry, expander, host);
                }
            }
            let out = eval_application(items, form.span, env, registry, expander, host)?;
            if crate::vm::Vm::is_park(&out) || crate::vm::run::handed(&out).is_some() {
                return Err(waits_in_callback(items[0].as_symbol(), form.span));
            }
            Ok(out)
        }
    }
}

pub(crate) fn waits_in_callback(word: Option<&str>, at: Span) -> EvalError {
    EvalError::native_fn(
        Arc::<str>::from(word.unwrap_or("wait")),
        "would wait inside a function that a built-in or an evaluated form runs, and such a call cannot be set aside; wait outside it",
        at,
    )
}

fn eval_atom(a: &Atom, span: Span, env: &Env) -> Result<Value> {
    match a {
        Atom::Symbol(name) => env
            .lookup(name)
            .ok_or_else(|| EvalError::unbound(name.as_str(), span)),
        Atom::Keyword(s) => Ok(Value::Keyword(crate::interner::intern(s.as_str()))),
        Atom::Str(s) => Ok(Value::Str(Arc::from(s.as_str()))),
        Atom::Int(n) => Ok(Value::Int(*n)),
        Atom::Float(n) => Ok(Value::Float(*n)),
        Atom::Bool(b) => Ok(Value::Bool(*b)),
    }
}

/// `'x` (Quote node from the reader) — yields the runtime value of x
/// without evaluation. Symbol → Value::Symbol; list → Value::List of
/// lowered children. Same semantics as the explicit `(quote x)`.
fn quoted_value(inner: &Spanned) -> Value {
    crate::code::spanned_to_value(inner)
}

/// Evaluate a quasiquoted form — unlike `quote`, `,expr` inside the form
/// is evaluated and substituted, and `,@expr` splices the evaluated list
/// into the enclosing list. Atoms lower to their runtime `Value`
/// equivalents (Symbol → Value::Symbol, etc.). A nested quote form is the
/// list `(quasiquote x)`, `(quote x)`, `(unquote x)` or `(unquote-splice x)`,
/// and only an unquote at the outermost level is evaluated.
fn quasiquote_eval<H: 'static>(
    form: &Spanned,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    quasiquote_at(form, 0, env, registry, expander, host)
}

fn quasiquote_at<H: 'static>(
    form: &Spanned,
    level: usize,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    use crate::code::{wrap_with_head_symbol, QUASIQUOTE, QUOTE, UNQUOTE, UNQUOTE_SPLICE};
    match &form.form {
        SpannedForm::Unquote(inner) if level == 0 => eval_in(env, registry, expander, inner, host),
        SpannedForm::UnquoteSplice(_) if level == 0 => Err(EvalError::bad_form(
            "unquote-splice",
            "`,@` only valid directly inside a list",
            form.span,
        )),
        SpannedForm::Unquote(inner) => Ok(wrap_with_head_symbol(
            UNQUOTE,
            quasiquote_at(inner, level - 1, env, registry, expander, host)?,
        )),
        SpannedForm::UnquoteSplice(inner) => Ok(wrap_with_head_symbol(
            UNQUOTE_SPLICE,
            quasiquote_at(inner, level - 1, env, registry, expander, host)?,
        )),
        SpannedForm::Quasiquote(inner) => Ok(wrap_with_head_symbol(
            QUASIQUOTE,
            quasiquote_at(inner, level + 1, env, registry, expander, host)?,
        )),
        SpannedForm::Quote(inner) => Ok(wrap_with_head_symbol(
            QUOTE,
            quasiquote_at(inner, level, env, registry, expander, host)?,
        )),
        SpannedForm::List(items) => {
            let mut out: Vec<Value> = Vec::with_capacity(items.len());
            for item in items {
                match &item.form {
                    SpannedForm::UnquoteSplice(inner) if level == 0 => {
                        let v = eval_in(env, registry, expander, inner, host)?;
                        match v {
                            Value::List(xs) => out.extend(xs.iter().cloned()),
                            Value::Nil => {}
                            other => {
                                return Err(EvalError::type_mismatch(
                                    "list",
                                    other.type_name(),
                                    item.span,
                                ))
                            }
                        }
                    }
                    _ => out.push(quasiquote_at(item, level, env, registry, expander, host)?),
                }
            }
            if out.is_empty() {
                Ok(Value::Nil)
            } else {
                Ok(Value::list(out))
            }
        }
        SpannedForm::Nil => Ok(Value::Nil),
        SpannedForm::Atom(a) => Ok(match a {
            Atom::Symbol(s) => Value::Symbol(crate::interner::intern(s.as_str())),
            Atom::Keyword(s) => Value::Keyword(crate::interner::intern(s.as_str())),
            Atom::Str(s) => Value::Str(Arc::from(s.as_str())),
            Atom::Int(n) => Value::Int(*n),
            Atom::Float(n) => Value::Float(*n),
            Atom::Bool(b) => Value::Bool(*b),
        }),
    }
}

// ── Function application ──────────────────────────────────────────────

fn eval_application<H: 'static>(
    items: &[Spanned],
    call_span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    let head_val = eval_in(env, registry, expander, &items[0], host)?;
    if let Some((nfn, f)) = inline_native(&head_val, items.len() - 1, registry) {
        return call_native_inline(nfn, f, items, call_span, env, registry, expander, host);
    }
    let mut args: Vec<Value> = Vec::with_capacity(items.len().saturating_sub(1));
    for arg_form in &items[1..] {
        args.push(eval_in(env, registry, expander, arg_form, host)?);
    }
    apply(&head_val, args, call_span, registry, expander, host)
}

const INLINE_ARGS: usize = 4;

fn inline_native<'v, 'r, H>(
    head: &'v Value,
    argc: usize,
    registry: &'r FnRegistry<H>,
) -> Option<(&'v NativeFn, &'r Arc<dyn NativeCallable<H>>)> {
    let Value::NativeFn(nfn) = head else {
        return None;
    };
    if argc > INLINE_ARGS {
        return None;
    }
    match &registry.lookup(&nfn.name)?.callable {
        FnImpl::Native(f) => Some((nfn, f)),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn call_native_inline<H: 'static>(
    nfn: &NativeFn,
    f: &Arc<dyn NativeCallable<H>>,
    items: &[Spanned],
    call_span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    let mut buffer: [Value; INLINE_ARGS] = std::array::from_fn(|_| Value::Nil);
    let count = items.len() - 1;
    for (slot, arg_form) in buffer.iter_mut().zip(&items[1..]) {
        *slot = eval_in(env, registry, expander, arg_form, host)?;
    }
    check_native_arity(nfn, count, call_span)?;
    f.call(&buffer[..count], host, call_span)
}

fn check_native_arity(nfn: &NativeFn, argc: usize, call_span: Span) -> Result<()> {
    if nfn.arity.check(argc).is_err() {
        return Err(EvalError::ArityMismatch {
            fn_name: nfn.name.clone(),
            expected: nfn.arity,
            got: argc,
            at: call_span,
        });
    }
    Ok(())
}

/// The registry entry behind a native function value, after the arity check.
fn native_entry<'r, H>(
    nfn: &NativeFn,
    argc: usize,
    call_span: Span,
    registry: &'r FnRegistry<H>,
) -> Result<&'r FnEntry<H>> {
    check_native_arity(nfn, argc, call_span)?;
    registry.lookup(&nfn.name).ok_or_else(|| {
        EvalError::native_fn(
            nfn.name.clone(),
            format!("native fn {} is not registered", nfn.name),
            call_span,
        )
    })
}

/// Call a native function's registry entry.
fn call_native<H: 'static>(
    entry: &FnEntry<H>,
    args: Vec<Value>,
    call_span: Span,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    match &entry.callable {
        FnImpl::Native(f) => f.call(&args, host, call_span),
        // The one place `args` is *moved* rather than lent. Nothing
        // downstream of here holds a second reference to any of them,
        // which is what lets an owned primitive read an honest
        // refcount and update an unaliased payload in place.
        FnImpl::Owned(f) => f.call(args, host, call_span),
        FnImpl::Higher(f) => {
            let caller = Caller::new(registry, expander);
            f.call(&args, host, &caller, call_span)
        }
        // The readiness check happens HERE, with `host` reborrowed
        // immutably, which is what makes the no-consume guarantee
        // structural: `f.ready` cannot touch the host mutably even
        // if its author wanted to.
        FnImpl::Awaitable(f) => {
            if f.ready(&args, host) {
                f.call(&args, host, call_span)
            } else {
                Ok(crate::vm::Vm::park())
            }
        }
    }
}

fn apply<H: 'static>(
    callee: &Value,
    args: Vec<Value>,
    call_span: Span,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    match callee {
        Value::NativeFn(nfn) => {
            let entry = native_entry(nfn, args.len(), call_span, registry)?;
            call_native(entry, args, call_span, registry, expander, host)
        }
        Value::Closure(c) => call_closure(c.clone(), args, call_span, registry, expander, host),
        Value::Foreign(any) => {
            if let Ok(cc) = any.clone().downcast::<crate::vm::run::CompiledClosure>() {
                let mut vm = crate::vm::Vm::for_callbacks();
                return call_compiled(&cc, args, call_span, registry, expander, host, &mut vm);
            }
            Err(EvalError::NotCallable {
                value_kind: callee.type_name(),
                at: call_span,
            })
        }
        other => Err(EvalError::NotCallable {
            value_kind: other.type_name(),
            at: call_span,
        }),
    }
}

pub(crate) fn call_compiled<H: 'static>(
    cc: &Arc<crate::vm::run::CompiledClosure>,
    args: Vec<Value>,
    call_span: Span,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
    vm: &mut crate::vm::Vm,
) -> Result<Value> {
    if registry.observer.is_none() && vm.runs(cc) {
        return vm.call_back(cc, args, call_span, registry, expander, host);
    }
    call_closure(
        cc.lift_to_closure(),
        args,
        call_span,
        registry,
        expander,
        host,
    )
}

// ── Tail-call optimization ────────────────────────────────────────
//
// Tatara-lisp guarantees TCO in the sense Scheme R7RS requires: a
// procedure call in tail position never grows the stack. This is
// implemented as a trampoline driven from `call_closure`.
//
// "Tail position" is the structural notion: the form whose value
// becomes the value of the surrounding form. The tail positions
// supported here:
//
//   * `if` — both branches
//   * `cond` / `when` / `unless` — last form of the matching body
//   * `begin` / `let` / `let*` / `letrec` — last form of the body
//   * `and` / `or` — last form when prior forms didn't short-circuit
//   * Lambda body — last form
//
// `eval_in_tail` mirrors `eval_in` but, for closure-application forms
// in tail position, returns `TailResult::Resume(closure, args)` rather
// than calling `apply`. The outer trampoline in `call_closure` then
// rebinds and loops without consuming a stack frame.

/// Result of tail-position evaluation.
enum TailResult<H> {
    /// Evaluation completed; here is the value.
    Done(Value),
    /// A tail call to a closure that the trampoline should re-enter
    /// rather than recursing into. Carries the closure to invoke,
    /// the already-evaluated arguments, and the call site span for
    /// arity-error attribution.
    Resume(Arc<Closure>, Vec<Value>, Span),
    /// A tail call to a primitive that takes its arguments by value
    /// (`register_owned_fn`), handed back so it runs AFTER the calling
    /// activation's frames are released (see `activate`).
    ///
    /// A tail call is the last thing its frame does, so releasing the frame
    /// first changes nothing a program can observe — and it drops the frame's
    /// own reference to every argument it passes. That is the difference
    /// between `(hash-map-set m k v)` copying `m` and updating it in place:
    /// the binding `m` is the second reference `Arc::get_mut` refuses on. A
    /// frame something captured keeps its bindings (the release is guarded),
    /// and then the primitive copies, as it always did.
    ///
    /// Carries the callable already looked up, so the registry scan is not
    /// paid twice.
    Apply(Arc<dyn OwnedCallable<H>>, Vec<Value>, Span),
}

/// Tail-position evaluation. Same semantics as `eval_in` for forms
/// that don't yield a closure tail call, but defers closure tail calls
/// to the trampoline.
fn eval_in_tail<H: 'static>(
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    form: &Spanned,
    host: &mut H,
) -> Result<TailResult<H>> {
    registry.step(form.span)?;
    match &form.form {
        SpannedForm::List(items) if !items.is_empty() => {
            // Special-form check first.
            if let Some(head_sym) = items[0].as_symbol() {
                if let Some(sf) = SpecialForm::from_symbol(head_sym) {
                    return eval_special_tail(sf, items, form.span, env, registry, expander, host);
                }
            }
            // Function application: evaluate head + args, then either
            // resume (closure) or apply (everything else).
            let head_val = eval_in(env, registry, expander, &items[0], host)?;
            if let Some((nfn, f)) = inline_native(&head_val, items.len() - 1, registry) {
                return call_native_inline(nfn, f, items, form.span, env, registry, expander, host)
                    .map(TailResult::Done);
            }
            let mut args: Vec<Value> = Vec::with_capacity(items.len().saturating_sub(1));
            for arg_form in &items[1..] {
                args.push(eval_in(env, registry, expander, arg_form, host)?);
            }
            match head_val {
                Value::Closure(c) => Ok(TailResult::Resume(c, args, form.span)),
                Value::NativeFn(nfn) => {
                    let entry = native_entry(&nfn, args.len(), form.span, registry)?;
                    match &entry.callable {
                        FnImpl::Owned(f) => Ok(TailResult::Apply(Arc::clone(f), args, form.span)),
                        _ => call_native(entry, args, form.span, registry, expander, host)
                            .map(TailResult::Done),
                    }
                }
                _ => apply(&head_val, args, form.span, registry, expander, host)
                    .map(TailResult::Done),
            }
        }
        // Atoms, Quote, Nil — no tail context to exploit; just compute.
        _ => eval_in(env, registry, expander, form, host).map(TailResult::Done),
    }
}

fn eval_special_tail<H: 'static>(
    sf: SpecialForm,
    items: &[Spanned],
    call_span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<TailResult<H>> {
    match sf {
        SpecialForm::If => {
            if items.len() < 3 || items.len() > 4 {
                return eval_special(sf, items, call_span, env, registry, expander, host)
                    .map(TailResult::Done);
            }
            let c = eval_in(env, registry, expander, &items[1], host)?;
            if c.is_truthy() {
                eval_in_tail(env, registry, expander, &items[2], host)
            } else if items.len() == 4 {
                eval_in_tail(env, registry, expander, &items[3], host)
            } else {
                Ok(TailResult::Done(Value::Nil))
            }
        }
        SpecialForm::Begin => {
            let body = &items[1..];
            if body.is_empty() {
                return Ok(TailResult::Done(Value::Nil));
            }
            for form in &body[..body.len() - 1] {
                eval_in(env, registry, expander, form, host)?;
            }
            eval_in_tail(env, registry, expander, body.last().unwrap(), host)
        }
        SpecialForm::When | SpecialForm::Unless => {
            if items.len() < 2 {
                return eval_special(sf, items, call_span, env, registry, expander, host)
                    .map(TailResult::Done);
            }
            let invert = matches!(sf, SpecialForm::Unless);
            let cond = eval_in(env, registry, expander, &items[1], host)?;
            let run = cond.is_truthy() ^ invert;
            if !run {
                return Ok(TailResult::Done(Value::Nil));
            }
            let body = &items[2..];
            if body.is_empty() {
                return Ok(TailResult::Done(Value::Nil));
            }
            for form in &body[..body.len() - 1] {
                eval_in(env, registry, expander, form, host)?;
            }
            eval_in_tail(env, registry, expander, body.last().unwrap(), host)
        }
        SpecialForm::Cond => {
            for clause in &items[1..] {
                let Some(clause_list) = clause.as_list() else {
                    return eval_special(sf, items, call_span, env, registry, expander, host)
                        .map(TailResult::Done);
                };
                if clause_list.is_empty() {
                    return eval_special(sf, items, call_span, env, registry, expander, host)
                        .map(TailResult::Done);
                }
                let is_else = clause_list[0].as_symbol() == Some("else");
                let cond_matches = if is_else {
                    true
                } else {
                    eval_in(env, registry, expander, &clause_list[0], host)?.is_truthy()
                };
                if cond_matches {
                    let body = &clause_list[1..];
                    if body.is_empty() {
                        return Ok(TailResult::Done(Value::Nil));
                    }
                    for form in &body[..body.len() - 1] {
                        eval_in(env, registry, expander, form, host)?;
                    }
                    return eval_in_tail(env, registry, expander, body.last().unwrap(), host);
                }
            }
            Ok(TailResult::Done(Value::Nil))
        }
        SpecialForm::Let | SpecialForm::LetStar | SpecialForm::LetRec => {
            eval_let_family_tail(sf, items, call_span, env, registry, expander, host)
        }
        SpecialForm::And => {
            let exprs = &items[1..];
            if exprs.is_empty() {
                return Ok(TailResult::Done(Value::Bool(true)));
            }
            // All but last: short-circuit.
            for e in &exprs[..exprs.len() - 1] {
                let v = eval_in(env, registry, expander, e, host)?;
                if !v.is_truthy() {
                    return Ok(TailResult::Done(v));
                }
            }
            // Last in tail position.
            eval_in_tail(env, registry, expander, exprs.last().unwrap(), host)
        }
        SpecialForm::Or => {
            let exprs = &items[1..];
            if exprs.is_empty() {
                return Ok(TailResult::Done(Value::Bool(false)));
            }
            for e in &exprs[..exprs.len() - 1] {
                let v = eval_in(env, registry, expander, e, host)?;
                if v.is_truthy() {
                    return Ok(TailResult::Done(v));
                }
            }
            eval_in_tail(env, registry, expander, exprs.last().unwrap(), host)
        }
        SpecialForm::Try => {
            // try/catch is delicate to TCO — preserving the catch
            // handler context across a tail call would require unwinding
            // through Resume. Punt: always run try in non-tail position.
            // Tail position inside the catch handler is fine; the body
            // simply doesn't trampoline a tail call past the try frame.
            sf_try(items, call_span, env, registry, expander, host).map(TailResult::Done)
        }
        SpecialForm::MacroexpandOne => {
            sf_macroexpand(items, call_span, env, registry, expander, host, false)
                .map(TailResult::Done)
        }
        SpecialForm::MacroexpandAll => {
            sf_macroexpand(items, call_span, env, registry, expander, host, true)
                .map(TailResult::Done)
        }
        SpecialForm::Delay => sf_delay(items, call_span, env).map(TailResult::Done),
        SpecialForm::Eval => {
            sf_eval(items, call_span, env, registry, expander, host).map(TailResult::Done)
        }
        // Non-tail forms: just evaluate normally.
        _ => {
            eval_special(sf, items, call_span, env, registry, expander, host).map(TailResult::Done)
        }
    }
}

/// Tail-aware evaluator for `let` / `let*` / `letrec`. Mirrors the
/// non-tail versions in `sf_let` / `sf_let_star` / `sf_letrec` but uses
/// `eval_in_tail` for the body's last form.
fn eval_let_family_tail<H: 'static>(
    sf: SpecialForm,
    items: &[Spanned],
    call_span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<TailResult<H>> {
    if items.len() < 3 {
        return Err(EvalError::bad_form(
            match sf {
                SpecialForm::Let => "let",
                SpecialForm::LetStar => "let*",
                SpecialForm::LetRec => "letrec",
                _ => "let-family",
            },
            "expected ((name expr)...) body...",
            call_span,
        ));
    }
    let bindings = parse_binding_list(
        &items[1],
        match sf {
            SpecialForm::Let => "let",
            SpecialForm::LetStar => "let*",
            SpecialForm::LetRec => "letrec",
            _ => "let-family",
        },
    )?;

    match sf {
        SpecialForm::Let => {
            let mut values = Vec::with_capacity(bindings.len());
            for (_, expr) in &bindings {
                values.push(eval_in(env, registry, expander, expr, host)?);
            }
            env.push();
            for ((name, _), val) in bindings.into_iter().zip(values) {
                env.define(name, val);
            }
        }
        SpecialForm::LetStar => {
            env.push();
            for (name, expr) in bindings {
                let v = eval_in(env, registry, expander, expr, host)?;
                env.define(name, v);
            }
        }
        SpecialForm::LetRec => {
            env.push();
            for (name, _) in &bindings {
                env.define(name.clone(), Value::Nil);
            }
            for (name, expr) in &bindings {
                let v = eval_in(env, registry, expander, expr, host)?;
                env.define(name.clone(), v);
            }
        }
        _ => unreachable!(),
    }

    let body = &items[2..];
    let result = if body.is_empty() {
        Ok(TailResult::Done(Value::Nil))
    } else {
        for form in &body[..body.len() - 1] {
            if let Err(e) = eval_in(env, registry, expander, form, host) {
                env.pop_scope();
                return Err(e);
            }
        }
        eval_in_tail(env, registry, expander, body.last().unwrap(), host)
    };
    env.pop_scope();
    result
}

/// External entry point for `Caller::apply_value` — the higher-order
/// primitive needs to invoke a callable Value back into the eval loop.
/// This is the same `apply` function above; it is exposed `pub(crate)`
/// at function visibility so the FFI module can reach it without
/// publishing the rest of the eval internals.
pub(crate) fn apply_external<H: 'static>(
    callee: &Value,
    args: Vec<Value>,
    call_span: Span,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    apply(callee, args, call_span, registry, expander, host)
}

/// Bind macro parameters onto the macro-time env.
///
/// The positional binding itself is NOT restated here: it runs the one
/// shared `MacroParams::bind_carrier` over the `Spanned` carrier — the same
/// loop the plain and span-preserving expanders use — and this function only
/// lowers the resulting per-index values Spanned→Value and defines them.
/// Before that lift this was a third copy of the loop, and the only one of
/// the three that knew nothing about `&optional`.
fn bind_macro_args(
    env: &mut Env,
    macro_name: &str,
    params: &MacroParams,
    args: &[Spanned],
    call_span: Span,
) -> Result<()> {
    let bound = params
        .bind_carrier(macro_name, args, call_span)
        .map_err(|e| {
            EvalError::native_fn(
                Arc::<str>::from(format!("macro {macro_name}")),
                e.to_string(),
                call_span,
            )
        })?;
    for (name, value) in params.names().into_iter().zip(bound.iter()) {
        env.define(Arc::<str>::from(name), spanned_to_value(value));
    }
    Ok(())
}

/// Apply a closure to arguments. Implements TCO: if the body's last
/// form is a tail call to another closure, the trampoline reuses the
/// stack frame instead of recursing. Self-recursion and mutual
/// recursion both bottom out into a loop.
/// How close to the end of the host stack a closure call may start before
/// the stack is extended. Comfortably above what one closure call's worth of
/// evaluator frames — `call_closure` down to the next `call_closure` — plus
/// the native primitive it may call can consume.
#[cfg(not(target_family = "wasm"))]
pub(crate) const STACK_RED_ZONE: usize = 256 * 1024;

/// How much stack one extension adds. Allocated lazily and freed on return,
/// so a shallow program never pays it.
#[cfg(not(target_family = "wasm"))]
pub(crate) const STACK_SEGMENT: usize = 8 * 1024 * 1024;

/// Invoke a closure: one non-tail call, counted against the budget's depth.
///
/// The tree-walker's recursion IS the host call stack, so before this a
/// closure nested past what the thread's fixed stack holds (4-6k frames on an
/// 8 MiB main thread) aborted the process. Two things now stand between a deep
/// recursion and that abort, and they are different in kind:
///
/// - **the depth bound** is the budget's `max_depth`: a semantic limit the
///   host chooses, refused as a catchable [`EvalError::BudgetExceeded`] naming
///   the function;
/// - **stack growth** makes the bound independent of the thread it runs on.
///   When fewer than [`STACK_RED_ZONE`] bytes remain, the call continues on a
///   fresh heap-allocated segment, so the thread's stack size stops being a
///   constant the depth bound has to be tuned under.
///
/// Tail calls do not reach here twice: the trampoline below reuses the frame,
/// which is why they neither count against the depth nor grow the stack.
fn call_closure<H: 'static>(
    closure: Arc<Closure>,
    args: Vec<Value>,
    call_span: Span,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    let _depth = registry
        .meter
        .enter(call_span)
        .map_err(|e| e.in_function(closure.name.as_ref()))?;
    #[cfg(not(target_family = "wasm"))]
    {
        stacker::maybe_grow(STACK_RED_ZONE, STACK_SEGMENT, || {
            call_closure_body(closure, args, call_span, registry, expander, host)
        })
    }
    #[cfg(target_family = "wasm")]
    {
        call_closure_body(closure, args, call_span, registry, expander, host)
    }
}

fn call_closure_body<H: 'static>(
    closure: Arc<Closure>,
    args: Vec<Value>,
    call_span: Span,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    let ended = crate::closed::mark();
    let mut current = closure;
    let mut current_args = args;
    let mut current_span = call_span;
    // Every exit leaves through the bottom, so the closure the trampoline ends
    // holding is let go of in one place (`Env::drop_releasing_defining_frame`).
    let outcome = loop {
        // Arity check. A refusal here is the caller's error: the callee never
        // entered, so neither arm of `observe` sees it.
        let required = current.params.len();
        let has_rest = current.rest.is_some();
        if !has_rest && current_args.len() != required {
            break Err(EvalError::ArityMismatch {
                fn_name: Arc::from("<closure>"),
                expected: Arity::Exact(required),
                got: current_args.len(),
                at: current_span,
            });
        }
        if has_rest && current_args.len() < required {
            break Err(EvalError::ArityMismatch {
                fn_name: Arc::from("<closure>"),
                expected: Arity::AtLeast(required),
                got: current_args.len(),
                at: current_span,
            });
        }

        // One activation, between the two arms of `observe`: every way out of
        // `activate` passes the `match` below exactly once.
        let call = crate::observe::Call {
            name: current.name.as_ref(),
            source: current.source,
            at: current_span,
        };
        if let Some(observer) = &registry.observer {
            let mut reentry =
                crate::ffi::Reentrant::new(registry, expander, host, &current.captured_env);
            match observer.enter_reentrant(&call, &current_args, &mut reentry) {
                Some(Ok(v)) => {
                    observer.leave(&call, crate::observe::Exit::Supplied(&v));
                    break Ok(v);
                }
                Some(Err(e)) => break leave(registry, &call, Err(e)),
                None => {}
            }
        }
        let args = std::mem::take(&mut current_args);
        match activate(&current, args, registry, expander, host) {
            Ok(TailResult::Done(v)) => break leave(registry, &call, Ok(v)),
            // The frame is already released, so the arguments this primitive
            // receives are held by nothing else the activation owned.
            Ok(TailResult::Apply(owned, args, at)) => {
                let result = owned
                    .call(args, host, at)
                    .map_err(|e| e.in_function(current.name.as_ref()));
                break leave(registry, &call, result);
            }
            Ok(TailResult::Resume(next, next_args, next_span)) => {
                if let Some(observer) = &registry.observer {
                    observer.leave(&call, crate::observe::Exit::TailCalled);
                }
                let finished = std::mem::replace(&mut current, next);
                Env::drop_releasing_defining_frame(finished);
                crate::closed::settle_many();
                current_args = next_args;
                current_span = next_span;
            }
            Err(e) => break leave(registry, &call, Err(e)),
        }
    };
    Env::drop_releasing_defining_frame(current);
    crate::closed::settle(ended);
    outcome
}

/// Report how an activation ended to the observer, record a raise in the
/// unwind trace, and pass the result through.
fn leave<H>(
    registry: &FnRegistry<H>,
    call: &crate::observe::Call<'_>,
    result: Result<Value>,
) -> Result<Value> {
    match &result {
        Ok(v) => {
            if let Some(observer) = &registry.observer {
                observer.leave(call, crate::observe::Exit::Returned(v));
            }
        }
        Err(e) => {
            if let Some(observer) = &registry.observer {
                observer.leave(call, crate::observe::Exit::Raised(e));
            }
            registry.unwind.push(call);
        }
    }
    result
}

/// Bind one activation's parameters and run its body, the last form in tail
/// position so a tail call can be trampolined by the caller.
///
/// The arguments are moved into the frame rather than cloned out of a vector
/// that is dropped right after: one reference-count round trip per argument
/// saved. It is not what makes in-place updates reach a program — that is the
/// frame release before `TailResult::Apply` — and `tests/tail_reuse.rs` stays
/// green with the clone put back.
#[inline]
fn activate<H: 'static>(
    current: &Arc<Closure>,
    args: Vec<Value>,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<TailResult<H>> {
    let captured = current.captured_env.frame_depth();
    let mut env = match &current.rest {
        None => current
            .captured_env
            .with_frame(current.params.iter().cloned().zip(args)),
        Some(rest_name) => {
            let mut args = args.into_iter();
            let mut bound: Vec<(Arc<str>, Value)> =
                current.params.iter().cloned().zip(args.by_ref()).collect();
            bound.push((rest_name.clone(), Value::list(args)));
            current.captured_env.with_frame(bound.into_iter())
        }
    };

    if registry.early_reuse {
        if let Some(moves) = registry.reuse.moves_for(current) {
            env.set_moves(moves);
        }
    }
    let step = eval_closure_body(&mut env, current, registry, expander, host);
    // The call's frames die with `env`. Release them while `step` — the
    // result, the tail callee, or the error — is still alive, so anything that
    // outlives the call is counted as holding what it holds.
    env.release_scope_frames(captured);
    step
}

/// The body of one activation in `env`: all but the last form for effect and
/// the last in tail position, so a tail call comes back as
/// [`TailResult::Resume`] for the trampoline.
fn eval_closure_body<H: 'static>(
    env: &mut Env,
    current: &Closure,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<TailResult<H>> {
    let body = &current.body;
    let Some((last, init)) = body.split_last() else {
        return Ok(TailResult::Done(Value::Nil));
    };
    let named = |e: EvalError| e.in_function(current.name.as_ref());
    for body_form in init {
        eval_in(env, registry, expander, body_form, host).map_err(named)?;
    }
    eval_in_tail(env, registry, expander, last, host).map_err(named)
}

// ── Special forms ─────────────────────────────────────────────────────

fn eval_special<H: 'static>(
    sf: SpecialForm,
    items: &[Spanned],
    call_span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    match sf {
        SpecialForm::Quote => sf_quote(items, call_span),
        SpecialForm::Quasiquote => {
            if items.len() != 2 {
                return Err(EvalError::bad_form(
                    "quasiquote",
                    format!("expected 1 arg, got {}", items.len() - 1),
                    call_span,
                ));
            }
            quasiquote_eval(&items[1], env, registry, expander, host)
        }
        SpecialForm::If => sf_if(items, call_span, env, registry, expander, host),
        SpecialForm::Cond => sf_cond(items, call_span, env, registry, expander, host),
        SpecialForm::When => sf_when_unless(items, call_span, env, registry, expander, host, false),
        SpecialForm::Unless => {
            sf_when_unless(items, call_span, env, registry, expander, host, true)
        }
        SpecialForm::Let => sf_let(items, call_span, env, registry, expander, host),
        SpecialForm::LetStar => sf_let_star(items, call_span, env, registry, expander, host),
        SpecialForm::LetRec => sf_letrec(items, call_span, env, registry, expander, host),
        SpecialForm::Lambda => sf_lambda(items, call_span, env),
        SpecialForm::Define => sf_define(items, call_span, env, registry, expander, host),
        SpecialForm::Set => sf_set(items, call_span, env, registry, expander, host),
        SpecialForm::Begin => sf_begin(&items[1..], env, registry, expander, host),
        SpecialForm::And => sf_and(&items[1..], env, registry, expander, host),
        SpecialForm::Or => sf_or(&items[1..], env, registry, expander, host),
        SpecialForm::Not => sf_not(items, call_span, env, registry, expander, host),
        SpecialForm::Try => sf_try(items, call_span, env, registry, expander, host),
        SpecialForm::MacroexpandOne => {
            sf_macroexpand(items, call_span, env, registry, expander, host, false)
        }
        SpecialForm::MacroexpandAll => {
            sf_macroexpand(items, call_span, env, registry, expander, host, true)
        }
        SpecialForm::Delay => sf_delay(items, call_span, env),
        SpecialForm::Eval => sf_eval(items, call_span, env, registry, expander, host),
        SpecialForm::Provide | SpecialForm::Require => Err(EvalError::bad_form(
            if matches!(sf, SpecialForm::Provide) { "provide" } else { "require" },
            "module-system forms are only valid at top level — wrap your call in (eval (quote ...)) if you really need it dynamic",
            call_span,
        )),
    }
}

/// Extract the head-symbol of a list form, or `None` if `form` isn't a
/// list whose head is a symbol. Used by the top-level dispatcher to
/// recognize module-system forms before macroexpansion.
fn head_symbol(form: &Spanned) -> Option<&str> {
    let SpannedForm::List(items) = &form.form else {
        return None;
    };
    items.first().and_then(Spanned::as_symbol)
}

/// Build a `Value::Error` with the given tag + message.
fn error_value(tag: &str, message: &str) -> Value {
    Value::Error(Arc::new(ErrorObj {
        tag: Arc::from(tag),
        message: Arc::from(message),
        data: Vec::new(),
    }))
}

/// Convert a `ModuleError` to the `EvalError::User` carrying a
/// `Value::Error`. This way module-system failures can be `(catch ...)`-ed
/// like any other thrown error.
fn module_error_to_eval(e: ModuleError, span: Span) -> EvalError {
    let (tag, message) = match &e {
        ModuleError::NotFound(_) => ("module-not-found", e.to_string()),
        ModuleError::Circular { .. } => ("circular-require", e.to_string()),
        ModuleError::NotExported(_, _) => ("not-exported", e.to_string()),
        // Its own tag, not `module-not-found`: a `(catch ...)` handler must be
        // able to tell "this program asked for something that isn't there"
        // from "this program asked for something the gate refuses to give it".
        ModuleError::Denied { .. } => ("module-denied", e.to_string()),
    };
    EvalError::User {
        value: error_value(tag, &message),
        at: span,
    }
}

fn sf_quote(items: &[Spanned], span: Span) -> Result<Value> {
    if items.len() != 2 {
        return Err(EvalError::bad_form(
            "quote",
            format!("expected 1 arg, got {}", items.len() - 1),
            span,
        ));
    }
    // Scheme / Clojure semantics: (quote x) returns the runtime
    // structural value of x. A bare symbol becomes Value::Symbol; a
    // list becomes Value::List of recursively-lowered items; etc.
    // This is what makes (car '(a b c)) return the symbol `a` —
    // exactly what users expect from a Lisp.
    Ok(crate::code::spanned_to_value(&items[1]))
}

fn sf_if<H: 'static>(
    items: &[Spanned],
    span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    if items.len() < 3 || items.len() > 4 {
        return Err(EvalError::bad_form(
            "if",
            format!("expected (if c t [e]), got {} subforms", items.len()),
            span,
        ));
    }
    let c = eval_in(env, registry, expander, &items[1], host)?;
    if c.is_truthy() {
        eval_in(env, registry, expander, &items[2], host)
    } else if items.len() == 4 {
        eval_in(env, registry, expander, &items[3], host)
    } else {
        Ok(Value::Nil)
    }
}

fn sf_cond<H: 'static>(
    items: &[Spanned],
    span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    for clause in &items[1..] {
        let Some(clause_list) = clause.as_list() else {
            return Err(EvalError::bad_form(
                "cond",
                "clause must be a list",
                clause.span,
            ));
        };
        if clause_list.is_empty() {
            return Err(EvalError::bad_form("cond", "empty clause", clause.span));
        }
        let is_else = clause_list[0].as_symbol() == Some("else");
        let cond_matches = if is_else {
            true
        } else {
            let v = eval_in(env, registry, expander, &clause_list[0], host)?;
            v.is_truthy()
        };
        if cond_matches {
            let mut last = Value::Nil;
            for expr in &clause_list[1..] {
                last = eval_in(env, registry, expander, expr, host)?;
            }
            return Ok(last);
        }
    }
    // No clause matched.
    let _ = span;
    Ok(Value::Nil)
}

fn sf_when_unless<H: 'static>(
    items: &[Spanned],
    span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
    invert: bool,
) -> Result<Value> {
    if items.len() < 2 {
        return Err(EvalError::bad_form(
            if invert { "unless" } else { "when" },
            "need a test",
            span,
        ));
    }
    let cond = eval_in(env, registry, expander, &items[1], host)?;
    let run = cond.is_truthy() ^ invert;
    if run {
        let mut last = Value::Nil;
        for expr in &items[2..] {
            last = eval_in(env, registry, expander, expr, host)?;
        }
        Ok(last)
    } else {
        Ok(Value::Nil)
    }
}

/// Parse a `((name expr) ...)` binding list into `[(name, &expr_spanned)]`.
fn parse_binding_list<'a>(
    list: &'a Spanned,
    form_name: &'static str,
) -> Result<Vec<(Arc<str>, &'a Spanned)>> {
    let bindings = list
        .as_list()
        .ok_or_else(|| EvalError::bad_form(form_name, "bindings must be a list", list.span))?;
    let mut out = Vec::with_capacity(bindings.len());
    for binding in bindings {
        let pair = binding.as_list().ok_or_else(|| {
            EvalError::bad_form(form_name, "each binding must be (name expr)", binding.span)
        })?;
        if pair.len() != 2 {
            return Err(EvalError::bad_form(
                form_name,
                "binding must be exactly (name expr)",
                binding.span,
            ));
        }
        let name = pair[0].as_symbol().ok_or_else(|| {
            EvalError::bad_form(form_name, "binding name must be a symbol", pair[0].span)
        })?;
        out.push((Arc::<str>::from(name), &pair[1]));
    }
    Ok(out)
}

fn sf_let<H: 'static>(
    items: &[Spanned],
    span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    if items.len() < 3 {
        return Err(EvalError::bad_form(
            "let",
            "expected (let ((name expr)...) body...)",
            span,
        ));
    }
    let bindings = parse_binding_list(&items[1], "let")?;
    // Parallel semantics: evaluate all RHS in the *outer* env, then
    // extend with new frame.
    let mut values = Vec::with_capacity(bindings.len());
    for (_, expr) in &bindings {
        values.push(eval_in(env, registry, expander, expr, host)?);
    }
    env.push();
    for ((name, _), val) in bindings.into_iter().zip(values) {
        env.define(name, val);
    }
    let result = eval_body(&items[2..], env, registry, expander, host);
    env.pop_scope();
    result
}

fn sf_let_star<H: 'static>(
    items: &[Spanned],
    span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    if items.len() < 3 {
        return Err(EvalError::bad_form(
            "let*",
            "expected (let* ((name expr)...) body...)",
            span,
        ));
    }
    let bindings = parse_binding_list(&items[1], "let*")?;
    env.push();
    for (name, expr) in bindings {
        let v = eval_in(env, registry, expander, expr, host)?;
        env.define(name, v);
    }
    let result = eval_body(&items[2..], env, registry, expander, host);
    env.pop_scope();
    result
}

fn sf_letrec<H: 'static>(
    items: &[Spanned],
    span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    if items.len() < 3 {
        return Err(EvalError::bad_form(
            "letrec",
            "expected (letrec ((name expr)...) body...)",
            span,
        ));
    }
    let bindings = parse_binding_list(&items[1], "letrec")?;
    env.push();
    // Pre-bind each name to Nil so RHS can self-reference (and cross-
    // reference). Then eval each RHS in order and rebind.
    for (name, _) in &bindings {
        env.define(name.clone(), Value::Nil);
    }
    for (name, expr) in &bindings {
        let v = eval_in(env, registry, expander, expr, host)?;
        env.define(name.clone(), v);
    }
    let result = eval_body(&items[2..], env, registry, expander, host);
    env.pop_scope();
    result
}

fn eval_body<H: 'static>(
    body: &[Spanned],
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    let mut last = Value::Nil;
    for form in body {
        last = eval_in(env, registry, expander, form, host)?;
    }
    Ok(last)
}

fn sf_lambda(items: &[Spanned], span: Span, env: &Env) -> Result<Value> {
    if items.len() < 3 {
        return Err(EvalError::bad_form(
            "lambda",
            "expected (lambda (params...) body...)",
            span,
        ));
    }
    // Empty `()` source parses as Nil, not List([]); accept both as
    // "no parameters". Anything else must be a List.
    let param_list: &[Spanned] = match &items[1].form {
        SpannedForm::Nil => &[],
        SpannedForm::List(xs) => xs.as_slice(),
        _ => {
            return Err(EvalError::bad_form(
                "lambda",
                "params must be a list",
                items[1].span,
            ))
        }
    };
    let (params, rest) = parse_lambda_params(param_list, items[1].span)?;
    let body = items[2..].to_vec();
    Ok(Value::Closure(Arc::new(Closure {
        params,
        rest,
        body,
        captured_env: env.clone(),
        source: span,
        name: None,
    })))
}

fn parse_lambda_params(list: &[Spanned], span: Span) -> Result<(Vec<Arc<str>>, Option<Arc<str>>)> {
    let mut params = Vec::new();
    let mut rest = None;
    let mut i = 0;
    while i < list.len() {
        let s = list[i]
            .as_symbol()
            .ok_or_else(|| EvalError::bad_form("lambda", "param must be a symbol", list[i].span))?;
        if s == "&rest" {
            let name = list
                .get(i + 1)
                .and_then(Spanned::as_symbol)
                .ok_or_else(|| EvalError::bad_form("lambda", "&rest needs a name", span))?;
            rest = Some(Arc::<str>::from(name));
            if i + 2 != list.len() {
                return Err(EvalError::bad_form(
                    "lambda",
                    "&rest must be the last param",
                    span,
                ));
            }
            break;
        }
        params.push(Arc::<str>::from(s));
        i += 1;
    }
    Ok((params, rest))
}

/// `(define name expr)` or `(define (name params...) body...)`
fn sf_define<H: 'static>(
    items: &[Spanned],
    span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    if items.len() < 3 {
        return Err(EvalError::bad_form(
            "define",
            "expected (define name expr) or (define (name args) body)",
            span,
        ));
    }
    match &items[1].form {
        SpannedForm::Atom(Atom::Symbol(name)) => {
            let v = eval_in(env, registry, expander, &items[2], host)?;
            env.define(Arc::<str>::from(name.as_str()), v);
            Ok(Value::Nil)
        }
        SpannedForm::List(head_list) => {
            if head_list.is_empty() {
                return Err(EvalError::bad_form(
                    "define",
                    "empty (name args) list",
                    items[1].span,
                ));
            }
            let name = head_list[0].as_symbol().ok_or_else(|| {
                EvalError::bad_form(
                    "define",
                    "first item in (name args) must be a symbol",
                    head_list[0].span,
                )
            })?;
            define_function(name, &head_list[1..], items, span, env)?;
            Ok(Value::Nil)
        }
        _ => Err(EvalError::bad_form(
            "define",
            "second form must be a symbol or (name args) list",
            items[1].span,
        )),
    }
}

pub(crate) fn define_function(
    name: &str,
    params: &[Spanned],
    items: &[Spanned],
    span: Span,
    env: &Env,
) -> Result<()> {
    let (params, rest) = parse_lambda_params(params, items[1].span)?;
    let closure = Arc::new(Closure {
        params,
        rest,
        body: items[2..].to_vec(),
        captured_env: env.clone(),
        source: span,
        name: Some(Arc::<str>::from(name)),
    });
    env.define(Arc::<str>::from(name), Value::Closure(closure));
    Ok(())
}

fn sf_set<H: 'static>(
    items: &[Spanned],
    span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    if items.len() != 3 {
        return Err(EvalError::bad_form(
            "set!",
            "expected (set! name expr)",
            span,
        ));
    }
    let name = items[1]
        .as_symbol()
        .ok_or_else(|| EvalError::bad_form("set!", "first arg must be a symbol", items[1].span))?;
    let v = eval_in(env, registry, expander, &items[2], host)?;
    assign(env, name, v, items[1].span).map(|()| Value::Nil)
}

pub(crate) fn assign(env: &Env, name: &str, v: Value, at: Span) -> Result<()> {
    if env.set(name, v) {
        Ok(())
    } else if let (true, Some(seal)) = (env.is_sealed_binding(name), env.seal()) {
        // Distinguishes a sealed write from an unbound name. The seal carries
        // its own reason, so this raise site does not assume which boundary
        // was crossed — it used to, and the assumption was wrong the moment a
        // second caller started sealing.
        Err(EvalError::SetSealed {
            name: name.into(),
            seal,
            at,
        })
    } else {
        Err(EvalError::unbound(name, at))
    }
}

fn sf_begin<H: 'static>(
    body: &[Spanned],
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    eval_body(body, env, registry, expander, host)
}

fn sf_and<H: 'static>(
    exprs: &[Spanned],
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    let mut last = Value::Bool(true);
    for e in exprs {
        last = eval_in(env, registry, expander, e, host)?;
        if !last.is_truthy() {
            return Ok(last);
        }
    }
    Ok(last)
}

fn sf_or<H: 'static>(
    exprs: &[Spanned],
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    let mut last = Value::Bool(false);
    for e in exprs {
        last = eval_in(env, registry, expander, e, host)?;
        if last.is_truthy() {
            return Ok(last);
        }
    }
    Ok(last)
}

fn sf_not<H: 'static>(
    items: &[Spanned],
    span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    if items.len() != 2 {
        return Err(EvalError::bad_form("not", "expected (not x)", span));
    }
    let v = eval_in(env, registry, expander, &items[1], host)?;
    Ok(Value::Bool(!v.is_truthy()))
}

/// `(try body... (catch (binding) handler...))` — evaluate body
/// sequentially. If any form raises an `EvalError::User` (Lisp
/// `(throw ...)`), bind the thrown Value to `binding` and run handler.
/// Other Rust-side errors (type mismatch, arity, etc.) are converted
/// to a `Value::Error` with tag `:runtime` so handlers can also
/// recover from them.
///
/// Form layout:
/// ```text
///   (try
///     body-expr
///     ...
///     (catch (e) handler-body...))
/// ```
/// The catch clause MUST be the last form. There can only be one
/// catch clause. Body forms before it are evaluated in order; the
/// last body form's value (or the handler's value, if caught) is
/// returned.
fn sf_try<H: 'static>(
    items: &[Spanned],
    span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    if items.len() < 3 {
        return Err(EvalError::bad_form(
            "try",
            "expected (try body... (catch (e) handler...))",
            span,
        ));
    }
    // The last form must be a catch clause.
    let catch_form = items.last().unwrap();
    let catch_list = catch_form.as_list().ok_or_else(|| {
        EvalError::bad_form(
            "try",
            "last form must be (catch (binding) handler...)",
            catch_form.span,
        )
    })?;
    if catch_list.is_empty() || catch_list[0].as_symbol() != Some("catch") {
        return Err(EvalError::bad_form(
            "try",
            "last form must be a (catch ...) clause",
            catch_form.span,
        ));
    }
    if catch_list.len() < 3 {
        return Err(EvalError::bad_form(
            "catch",
            "expected (catch (binding) handler...)",
            catch_form.span,
        ));
    }
    let binding_list = catch_list[1].as_list().ok_or_else(|| {
        EvalError::bad_form(
            "catch",
            "binding must be a 1-element list (e)",
            catch_list[1].span,
        )
    })?;
    if binding_list.len() != 1 {
        return Err(EvalError::bad_form(
            "catch",
            "binding must bind exactly one symbol",
            catch_list[1].span,
        ));
    }
    let binding_name = binding_list[0].as_symbol().ok_or_else(|| {
        EvalError::bad_form("catch", "binding must be a symbol", binding_list[0].span)
    })?;

    let body = &items[1..items.len() - 1];
    let mut last = Value::Nil;
    for form in body {
        match eval_in(env, registry, expander, form, host) {
            Ok(v) => {
                last = v;
            }
            Err(e) if !e.is_catchable() => return Err(e),
            Err(EvalError::User { value, .. }) => {
                registry.unwind.clear();
                return run_catch_handler(
                    binding_name,
                    value,
                    &catch_list[2..],
                    env,
                    registry,
                    expander,
                    host,
                );
            }
            Err(other) => {
                // Convert any other runtime error into a Value::Error
                // so catch can still observe it. Tag :runtime
                // distinguishes from user-thrown errors.
                let value = other.caught_value();
                registry.unwind.clear();
                return run_catch_handler(
                    binding_name,
                    value,
                    &catch_list[2..],
                    env,
                    registry,
                    expander,
                    host,
                );
            }
        }
    }
    Ok(last)
}

fn run_catch_handler<H: 'static>(
    binding_name: &str,
    error_value: Value,
    handler_body: &[Spanned],
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    env.push();
    env.define(Arc::<str>::from(binding_name), error_value);
    let mut last = Value::Nil;
    for form in handler_body {
        match eval_in(env, registry, expander, form, host) {
            Ok(v) => last = v,
            Err(e) => {
                env.pop_scope();
                return Err(e);
            }
        }
    }
    env.pop_scope();
    Ok(last)
}

/// `(eval form)` — evaluate the runtime Value `form` as code. The
/// argument is itself evaluated first to obtain the form (typically
/// a quoted list). The form is then lifted to Spanned, fully expanded
/// (in case it contains macro calls), and evaluated in the current
/// env. Returns the result.
///
/// Unlocks runtime metaprogramming: `(eval (read-string source))` is
/// the canonical "compile + run from string" pattern.
fn sf_eval<H: 'static>(
    items: &[Spanned],
    call_span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
) -> Result<Value> {
    if items.len() != 2 {
        return Err(EvalError::bad_form(
            "eval",
            "expected (eval form)",
            call_span,
        ));
    }
    let form_value = eval_in(env, registry, expander, &items[1], host)?;
    let form_spanned = crate::code::value_to_spanned(&form_value, call_span)
        .map_err(|reason| EvalError::native_fn(Arc::<str>::from("eval"), reason, call_span))?;
    let expanded = fully_expand_with(&form_spanned, registry, expander, env, host)?;
    eval_in(env, registry, expander, &expanded, host)
}

/// `(delay expr)` — wrap `expr` in a `Value::Promise` whose first
/// `force` evaluates the body once and caches. The body becomes the
/// closure body of a 0-arity lambda capturing the current env, then
/// stored as the promise's pending state.
fn sf_delay(items: &[Spanned], call_span: Span, env: &Env) -> Result<Value> {
    if items.len() != 2 {
        return Err(EvalError::bad_form(
            "delay",
            "expected (delay expr)",
            call_span,
        ));
    }
    let body = vec![items[1].clone()];
    let thunk = Arc::new(Closure {
        params: Vec::new(),
        rest: None,
        body,
        captured_env: env.clone(),
        source: call_span,
        name: None,
    });
    Ok(Value::Promise(Arc::new(std::sync::Mutex::new(
        crate::value::PromiseState::Pending(thunk),
    ))))
}

/// `(macroexpand-1 form)` and `(macroexpand form)` — return the
/// expansion of `form` as a Value. `form` is evaluated to obtain a
/// source-form Value (typically a quoted list); we lift it back to a
/// Spanned, run one (macroexpand-1) or full (macroexpand) expansion,
/// then convert the result Value back.
///
/// Useful for debugging macros — see exactly what the expander
/// produces given a sample input.
fn sf_macroexpand<H: 'static>(
    items: &[Spanned],
    call_span: Span,
    env: &mut Env,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    host: &mut H,
    fully: bool,
) -> Result<Value> {
    if items.len() != 2 {
        return Err(EvalError::bad_form(
            if fully {
                "macroexpand"
            } else {
                "macroexpand-1"
            },
            "expected (macroexpand[-1] form)",
            call_span,
        ));
    }
    // Evaluate the argument to obtain a source-form Value.
    let form_value = eval_in(env, registry, expander, &items[1], host)?;
    // Lift to Spanned so the expander can walk it.
    let form_spanned = crate::code::value_to_spanned(&form_value, call_span).map_err(|reason| {
        EvalError::native_fn(
            Arc::<str>::from(if fully {
                "macroexpand"
            } else {
                "macroexpand-1"
            }),
            reason,
            call_span,
        )
    })?;

    // Build a fresh interpreter-style call into the same expander/registry.
    // We can't recursively call self.fully_expand or self.expand_macro_call
    // here because we don't have &mut Interpreter. Instead, we do the
    // single-step or recursive expansion ourselves via the same
    // primitives that the Interpreter uses.
    let expanded = if fully {
        fully_expand_with(&form_spanned, registry, expander, env, host)?
    } else {
        macroexpand_one(&form_spanned, registry, expander, env, host)?
    };

    Ok(crate::code::spanned_to_value(&expanded))
}

/// Free-function variant of `Interpreter::expand_macro_call`. Takes the
/// state pieces explicitly so it can be called from a special form
/// (where we don't have `&mut Interpreter` available).
fn expand_one_macro_call<H: 'static>(
    macro_name: &str,
    args: &[Spanned],
    call_span: Span,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    parent_env: &Env,
    host: &mut H,
) -> Result<Spanned> {
    let def: MacroDef = expander.get_macro(macro_name).cloned().ok_or_else(|| {
        EvalError::native_fn(
            Arc::<str>::from(macro_name),
            "macro disappeared during expansion",
            call_span,
        )
    })?;
    let body_spanned = Spanned::from_sexp_at(&def.body, call_span);
    // First expand any macros inside the body itself.
    let body_expanded = fully_expand_with(&body_spanned, registry, expander, parent_env, host)?;

    let mut macro_env = parent_env.clone();
    macro_env.push();
    bind_macro_args(&mut macro_env, &def.name, &def.params, args, call_span)?;
    let result = eval_in(&mut macro_env, registry, expander, &body_expanded, host);
    macro_env.release_scope();
    let result = result?;

    crate::code::value_to_spanned(&result, call_span).map_err(|reason| {
        EvalError::native_fn(
            Arc::<str>::from(format!("macro {macro_name}")),
            reason,
            call_span,
        )
    })
}

/// Free-function variant of `Interpreter::fully_expand`. Recursively
/// expands every macro call in the form tree, terminating at fixed
/// point.
pub(crate) fn fully_expand_with<H: 'static>(
    form: &Spanned,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    parent_env: &Env,
    host: &mut H,
) -> Result<Spanned> {
    if expander.is_empty() {
        return Ok(form.clone());
    }
    expand_recursive_with(form, registry, expander, parent_env, host)
}

fn expand_recursive_with<H: 'static>(
    form: &Spanned,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    parent_env: &Env,
    host: &mut H,
) -> Result<Spanned> {
    match &form.form {
        SpannedForm::List(items) if !items.is_empty() => {
            if let Some(head) = items[0].as_symbol() {
                if expander.has(head) {
                    let expanded = expand_one_macro_call(
                        head,
                        &items[1..],
                        form.span,
                        registry,
                        expander,
                        parent_env,
                        host,
                    )?;
                    return expand_recursive_with(&expanded, registry, expander, parent_env, host);
                }
            }
            let mut out = Vec::with_capacity(items.len());
            for child in items {
                out.push(expand_recursive_with(
                    child, registry, expander, parent_env, host,
                )?);
            }
            Ok(Spanned::new(form.span, SpannedForm::List(out)))
        }
        SpannedForm::Quote(_) => Ok(form.clone()),
        SpannedForm::Quasiquote(inner) => Ok(Spanned::new(
            form.span,
            SpannedForm::Quasiquote(Box::new(expand_inside_quasiquote_with(
                inner, registry, expander, parent_env, host,
            )?)),
        )),
        _ => Ok(form.clone()),
    }
}

fn expand_inside_quasiquote_with<H: 'static>(
    form: &Spanned,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    parent_env: &Env,
    host: &mut H,
) -> Result<Spanned> {
    expand_quasiquote_body(form, 0, &mut |inner| {
        expand_recursive_with(inner, registry, expander, parent_env, host)
    })
}

fn expand_quasiquote_body(
    form: &Spanned,
    level: usize,
    expand: &mut dyn FnMut(&Spanned) -> Result<Spanned>,
) -> Result<Spanned> {
    let wrap = |make: fn(Box<Spanned>) -> SpannedForm, inner: Spanned| {
        Ok(Spanned::new(form.span, make(Box::new(inner))))
    };
    match &form.form {
        SpannedForm::Unquote(inner) if level == 0 => wrap(SpannedForm::Unquote, expand(inner)?),
        SpannedForm::UnquoteSplice(inner) if level == 0 => {
            wrap(SpannedForm::UnquoteSplice, expand(inner)?)
        }
        SpannedForm::Unquote(inner) => wrap(
            SpannedForm::Unquote,
            expand_quasiquote_body(inner, level - 1, expand)?,
        ),
        SpannedForm::UnquoteSplice(inner) => wrap(
            SpannedForm::UnquoteSplice,
            expand_quasiquote_body(inner, level - 1, expand)?,
        ),
        SpannedForm::Quasiquote(inner) => wrap(
            SpannedForm::Quasiquote,
            expand_quasiquote_body(inner, level + 1, expand)?,
        ),
        SpannedForm::Quote(inner) => wrap(
            SpannedForm::Quote,
            expand_quasiquote_body(inner, level, expand)?,
        ),
        SpannedForm::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(expand_quasiquote_body(item, level, expand)?);
            }
            Ok(Spanned::new(form.span, SpannedForm::List(out)))
        }
        SpannedForm::Nil | SpannedForm::Atom(_) => Ok(form.clone()),
    }
}

/// One-step macroexpansion: expand ONLY the head call if it's a macro;
/// otherwise return form unchanged. Children are NOT expanded.
fn macroexpand_one<H: 'static>(
    form: &Spanned,
    registry: &FnRegistry<H>,
    expander: &SpannedExpander,
    parent_env: &Env,
    host: &mut H,
) -> Result<Spanned> {
    if let SpannedForm::List(items) = &form.form {
        if let Some(head) = items.first().and_then(Spanned::as_symbol) {
            if expander.has(head) {
                return expand_one_macro_call(
                    head,
                    &items[1..],
                    form.span,
                    registry,
                    expander,
                    parent_env,
                    host,
                );
            }
        }
    }
    Ok(form.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitive::install_primitives;
    use tatara_lisp::read_spanned;

    struct NoHost;

    fn eval_ok(src: &str) -> Value {
        let forms = read_spanned(src).unwrap();
        let mut i: Interpreter<NoHost> = Interpreter::new();
        install_primitives(&mut i);
        let mut host = NoHost;
        i.eval_program(&forms, &mut host).unwrap()
    }

    fn eval_err(src: &str) -> EvalError {
        let forms = read_spanned(src).unwrap();
        let mut i: Interpreter<NoHost> = Interpreter::new();
        install_primitives(&mut i);
        let mut host = NoHost;
        i.eval_program(&forms, &mut host).unwrap_err()
    }

    // ── Literals + symbol lookup ──────────────────────────────────

    #[test]
    fn literal_int() {
        assert!(matches!(eval_ok("42"), Value::Int(42)));
    }

    #[test]
    fn unbound_symbol_errors() {
        let e = eval_err("no-such-var");
        assert!(matches!(e, EvalError::UnboundSymbol { .. }));
    }

    #[test]
    fn quote_returns_runtime_list_of_symbols() {
        // Scheme/Clojure semantics: '(a b c) yields a runtime list of
        // three symbols, not a wrapped source-form Sexp.
        let v = eval_ok("'(a b c)");
        match v {
            Value::List(xs) => {
                assert_eq!(xs.len(), 3);
                assert!(matches!(&xs[0], Value::Symbol(s) if s.as_ref() == "a"));
                assert!(matches!(&xs[1], Value::Symbol(s) if s.as_ref() == "b"));
                assert!(matches!(&xs[2], Value::Symbol(s) if s.as_ref() == "c"));
            }
            other => panic!("{other:?}"),
        }
    }

    // ── Arithmetic via primitives ─────────────────────────────────

    #[test]
    fn add_ints() {
        assert!(matches!(eval_ok("(+ 1 2 3)"), Value::Int(6)));
    }

    #[test]
    fn sub_divides_float() {
        match eval_ok("(- 10 3)") {
            Value::Int(7) => {}
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn division_by_zero_errors() {
        assert!(matches!(
            eval_err("(/ 1 0)"),
            EvalError::DivisionByZero { .. }
        ));
    }

    // ── Conditionals ──────────────────────────────────────────────

    #[test]
    fn if_truthy_branch() {
        assert!(matches!(eval_ok("(if #t 1 2)"), Value::Int(1)));
    }

    #[test]
    fn if_falsy_branch() {
        assert!(matches!(eval_ok("(if #f 1 2)"), Value::Int(2)));
    }

    #[test]
    fn if_no_else_returns_nil() {
        assert!(matches!(eval_ok("(if #f 1)"), Value::Nil));
    }

    #[test]
    fn cond_picks_first_match() {
        assert!(matches!(
            eval_ok("(cond (#f 1) (#t 2) (else 3))"),
            Value::Int(2)
        ));
    }

    #[test]
    fn cond_falls_through_to_else() {
        assert!(matches!(
            eval_ok("(cond (#f 1) (#f 2) (else 3))"),
            Value::Int(3)
        ));
    }

    #[test]
    fn when_runs_body_if_true() {
        assert!(matches!(eval_ok("(when #t 99)"), Value::Int(99)));
        assert!(matches!(eval_ok("(when #f 99)"), Value::Nil));
    }

    // ── Let forms ─────────────────────────────────────────────────

    #[test]
    fn let_binds_and_evaluates_body() {
        assert!(matches!(
            eval_ok("(let ((x 10) (y 20)) (+ x y))"),
            Value::Int(30)
        ));
    }

    #[test]
    fn let_star_sequential_bindings() {
        assert!(matches!(
            eval_ok("(let* ((x 5) (y (+ x 1))) (+ x y))"),
            Value::Int(11)
        ));
    }

    #[test]
    fn letrec_mutual_recursion() {
        let v = eval_ok(
            "(letrec ((even? (lambda (n) (if (= n 0) #t (odd? (- n 1)))))
                      (odd?  (lambda (n) (if (= n 0) #f (even? (- n 1))))))
               (even? 10))",
        );
        assert!(matches!(v, Value::Bool(true)));
    }

    // ── Lambda + closure ──────────────────────────────────────────

    #[test]
    fn lambda_applies() {
        assert!(matches!(
            eval_ok("((lambda (x y) (+ x y)) 3 4)"),
            Value::Int(7)
        ));
    }

    #[test]
    fn lambda_closes_over_env() {
        assert!(matches!(
            eval_ok("(let ((n 10)) ((lambda (x) (+ x n)) 5))"),
            Value::Int(15)
        ));
    }

    #[test]
    fn closure_captures_by_value_at_creation() {
        // make-adder style — the returned closure should capture n=5 even
        // though the outer let scope has exited.
        let v = eval_ok(
            "(define make-adder (lambda (n) (lambda (x) (+ x n))))
             (define add5 (make-adder 5))
             (add5 10)",
        );
        assert!(matches!(v, Value::Int(15)));
    }

    #[test]
    fn rest_args_collect_into_list() {
        let v = eval_ok("((lambda (x &rest rs) (length rs)) 1 2 3 4 5)");
        assert!(matches!(v, Value::Int(4)));
    }

    #[test]
    fn closure_arity_mismatch() {
        let e = eval_err("((lambda (x y) (+ x y)) 1)");
        assert!(matches!(e, EvalError::ArityMismatch { .. }));
    }

    // ── Define + set! ─────────────────────────────────────────────

    #[test]
    fn define_then_use() {
        assert!(matches!(eval_ok("(define x 42) x"), Value::Int(42)));
    }

    #[test]
    fn define_function_shorthand() {
        assert!(matches!(
            eval_ok("(define (sq x) (* x x)) (sq 6)"),
            Value::Int(36)
        ));
    }

    #[test]
    fn set_mutates_existing() {
        assert!(matches!(
            eval_ok("(define x 1) (set! x 99) x"),
            Value::Int(99)
        ));
    }

    #[test]
    fn set_unbound_errors() {
        let e = eval_err("(set! nope 1)");
        assert!(matches!(e, EvalError::UnboundSymbol { .. }));
    }

    // ── begin / and / or / not ────────────────────────────────────

    #[test]
    fn begin_returns_last() {
        assert!(matches!(eval_ok("(begin 1 2 3)"), Value::Int(3)));
    }

    #[test]
    fn and_short_circuits() {
        assert!(matches!(eval_ok("(and 1 #f 2)"), Value::Bool(false)));
        assert!(matches!(eval_ok("(and 1 2 3)"), Value::Int(3)));
        assert!(matches!(eval_ok("(and)"), Value::Bool(true)));
    }

    #[test]
    fn or_short_circuits() {
        assert!(matches!(eval_ok("(or #f #f 7)"), Value::Int(7)));
        assert!(matches!(eval_ok("(or #f #f)"), Value::Bool(false)));
        assert!(matches!(eval_ok("(or)"), Value::Bool(false)));
    }

    #[test]
    fn not_inverts() {
        assert!(matches!(eval_ok("(not #t)"), Value::Bool(false)));
        assert!(matches!(eval_ok("(not #f)"), Value::Bool(true)));
        assert!(matches!(eval_ok("(not 42)"), Value::Bool(false)));
    }

    // ── Recursion ─────────────────────────────────────────────────

    #[test]
    fn recursive_factorial() {
        let v = eval_ok(
            "(define (fact n)
               (if (= n 0) 1 (* n (fact (- n 1)))))
             (fact 6)",
        );
        assert!(matches!(v, Value::Int(720)));
    }

    #[test]
    fn recursive_length() {
        let v = eval_ok(
            "(define (len xs)
               (if (null? xs) 0 (+ 1 (len (cdr xs)))))
             (len (list 1 2 3 4 5))",
        );
        assert!(matches!(v, Value::Int(5)));
    }

    // ── Host context reachable via register_fn ────────────────────

    // ── Quasiquote ────────────────────────────────────────────────

    #[test]
    fn quasiquote_plain_list_is_runtime_list() {
        let v = eval_ok("`(a b c)");
        match v {
            Value::List(xs) => {
                assert_eq!(xs.len(), 3);
                assert!(matches!(&xs[0], Value::Symbol(s) if s.as_ref() == "a"));
                assert!(matches!(&xs[1], Value::Symbol(s) if s.as_ref() == "b"));
                assert!(matches!(&xs[2], Value::Symbol(s) if s.as_ref() == "c"));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn quasiquote_unquote_substitutes_evaluated_value() {
        let v = eval_ok("(let ((x 42)) `(a ,x c))");
        match v {
            Value::List(xs) => {
                assert_eq!(xs.len(), 3);
                assert!(matches!(&xs[1], Value::Int(42)));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn quasiquote_unquote_arbitrary_expr() {
        let v = eval_ok("`(x ,(+ 1 2 3) y)");
        match v {
            Value::List(xs) => {
                assert!(matches!(&xs[1], Value::Int(6)));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn quasiquote_splice_inlines_list() {
        let v = eval_ok("`(a ,@(list 1 2 3) b)");
        match v {
            Value::List(xs) => {
                assert_eq!(xs.len(), 5);
                assert!(matches!(&xs[0], Value::Symbol(s) if s.as_ref() == "a"));
                assert!(matches!(&xs[1], Value::Int(1)));
                assert!(matches!(&xs[2], Value::Int(2)));
                assert!(matches!(&xs[3], Value::Int(3)));
                assert!(matches!(&xs[4], Value::Symbol(s) if s.as_ref() == "b"));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn quasiquote_splice_empty_list_splices_nothing() {
        let v = eval_ok("`(a ,@(list) b)");
        match v {
            Value::List(xs) => {
                assert_eq!(xs.len(), 2);
                assert!(matches!(&xs[0], Value::Symbol(s) if s.as_ref() == "a"));
                assert!(matches!(&xs[1], Value::Symbol(s) if s.as_ref() == "b"));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn quasiquote_splice_non_list_errors() {
        let e = eval_err("`(a ,@42)");
        assert!(matches!(e, EvalError::TypeMismatch { .. }));
    }

    #[test]
    fn quasiquote_atom_yields_atom_value() {
        assert!(matches!(eval_ok("`foo"), Value::Symbol(s) if s.as_ref() == "foo"));
        assert!(matches!(eval_ok("`42"), Value::Int(42)));
    }

    #[test]
    fn quasiquote_with_nested_list_and_unquote() {
        // `(foo (bar ,x) baz) where x=99 → (foo (bar 99) baz)
        let v = eval_ok("(let ((x 99)) `(foo (bar ,x) baz))");
        match v {
            Value::List(xs) => {
                assert_eq!(xs.len(), 3);
                match &xs[1] {
                    Value::List(inner) => {
                        assert!(matches!(&inner[1], Value::Int(99)));
                    }
                    other => panic!("{other:?}"),
                }
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn quasiquote_symbol_keyword_distinction_preserved() {
        let v = eval_ok("`(:key val)");
        match v {
            Value::List(xs) => {
                assert!(matches!(&xs[0], Value::Keyword(s) if s.as_ref() == "key"));
                assert!(matches!(&xs[1], Value::Symbol(s) if s.as_ref() == "val"));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn bare_unquote_outside_quasiquote_errors() {
        let e = eval_err(",x");
        assert!(matches!(e, EvalError::BadSpecialForm { .. }));
    }

    // ── Host context reachable via register_fn ────────────────────

    #[test]
    fn native_fn_reads_host_state() {
        struct Counter {
            n: i64,
        }
        let forms = read_spanned("(bump) (bump) (bump) (cur)").unwrap();
        let mut i: Interpreter<Counter> = Interpreter::new();
        install_primitives(&mut i);
        i.register_fn(
            "bump",
            Arity::Exact(0),
            |_args: &[Value], host: &mut Counter, _span| {
                host.n += 1;
                Ok(Value::Int(host.n))
            },
        );
        i.register_fn(
            "cur",
            Arity::Exact(0),
            |_args: &[Value], host: &mut Counter, _span| Ok(Value::Int(host.n)),
        );
        let mut host = Counter { n: 0 };
        let v = i.eval_program(&forms, &mut host).unwrap();
        assert!(matches!(v, Value::Int(3)));
    }

    // ── Typed FFI registration ────────────────────────────────────

    struct Ctx {
        records: Vec<(String, i64)>,
    }

    #[test]
    fn register_typed1_marshals_string_arg() {
        let mut i: Interpreter<Ctx> = Interpreter::new();
        install_primitives(&mut i);
        i.register_typed1("greet", |_h: &mut Ctx, name: String| -> Result<String> {
            Ok(format!("hello {name}"))
        });
        let forms = read_spanned(r#"(greet "luis")"#).unwrap();
        let mut h = Ctx { records: vec![] };
        let v = i.eval_program(&forms, &mut h).unwrap();
        match v {
            Value::Str(s) => assert_eq!(&*s, "hello luis"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn register_typed2_marshals_host_state_mutation() {
        let mut i: Interpreter<Ctx> = Interpreter::new();
        install_primitives(&mut i);
        i.register_typed2(
            "record",
            |h: &mut Ctx, name: String, n: i64| -> Result<()> {
                h.records.push((name, n));
                Ok(())
            },
        );
        let forms = read_spanned(r#"(record "a" 1) (record "b" 2)"#).unwrap();
        let mut h = Ctx { records: vec![] };
        let _ = i.eval_program(&forms, &mut h).unwrap();
        assert_eq!(h.records.len(), 2);
        assert_eq!(h.records[0], ("a".to_string(), 1));
        assert_eq!(h.records[1], ("b".to_string(), 2));
    }

    #[test]
    fn register_typed_arg_type_mismatch_surfaces_at_call_site() {
        let mut i: Interpreter<Ctx> = Interpreter::new();
        install_primitives(&mut i);
        i.register_typed1("needs-int", |_h: &mut Ctx, n: i64| -> Result<i64> {
            Ok(n + 1)
        });
        let forms = read_spanned(r#"(needs-int "not-a-number")"#).unwrap();
        let mut h = Ctx { records: vec![] };
        let err = i.eval_program(&forms, &mut h).unwrap_err();
        assert!(matches!(
            err,
            EvalError::TypeMismatch {
                expected: "integer",
                ..
            }
        ));
    }

    #[test]
    fn register_typed3_three_args() {
        let mut i: Interpreter<Ctx> = Interpreter::new();
        install_primitives(&mut i);
        i.register_typed3(
            "triple-sum",
            |_h: &mut Ctx, a: i64, b: i64, c: i64| -> Result<i64> { Ok(a + b + c) },
        );
        let forms = read_spanned("(triple-sum 10 20 30)").unwrap();
        let mut h = Ctx { records: vec![] };
        let v = i.eval_program(&forms, &mut h).unwrap();
        assert!(matches!(v, Value::Int(60)));
    }

    // ── User macros via defmacro ──────────────────────────────────

    // ── expansion is BOUNDED ───────────────────────────────────────
    //
    // Measured before the bound existed: `(defmacro forever (x) `(forever
    // ,x))` followed by `(forever 1)` produced
    //
    //     thread 'main' has overflowed its stack
    //     fatal runtime error: stack overflow, aborting
    //
    // Uncatchable, and at BUILD time — a runaway macro took the compiler down
    // instead of failing the compilation. For a language whose stated aim is
    // safe metaprogramming, that is the worst place to have this hole.

    /// **A self-referential macro is a typed error, and it names the macro.**
    #[test]
    fn a_runaway_macro_is_a_typed_error_that_names_the_macro() {
        let err = eval_err("(defmacro forever (x) `(forever ,x))\n(forever 1)");
        match err {
            EvalError::MacroExpansionLimit {
                ref macro_name,
                limit,
                ..
            } => {
                assert_eq!(&**macro_name, "forever", "the error must name the culprit");
                assert_eq!(limit, DEFAULT_MACRO_EXPANSION_LIMIT);
            }
            other => panic!("expected MacroExpansionLimit, got {other:?}"),
        }
    }

    /// A mutually-recursive PAIR must also be caught. A guard that only
    /// noticed direct self-reference would miss the two-macro cycle, which is
    /// the form a real codebase actually produces.
    #[test]
    fn a_mutually_recursive_macro_pair_is_caught_too() {
        let err =
            eval_err("(defmacro ping (x) `(pong ,x))\n(defmacro pong (x) `(ping ,x))\n(ping 1)");
        assert!(
            matches!(err, EvalError::MacroExpansionLimit { .. }),
            "a two-macro cycle must be bounded as well: {err:?}"
        );
    }

    /// **Anti-vacuity, and the reason the counter charges REWRITES rather
    /// than structural descent.** A deeply-nested but finite form is
    /// legitimate work: it terminates on its own, and bounding descent would
    /// reject honest programs while still letting a cycle run forever.
    ///
    /// 400 nesting levels is well past the 256 rewrite ceiling, so this fails
    /// if the budget is charged for descent.
    #[test]
    fn deep_but_finite_nesting_is_not_charged_to_the_expansion_budget() {
        let mut src = String::from("(defmacro id1 (x) x)\n");
        src.push_str(&"(+ 1 ".repeat(400));
        src.push_str("(id1 7)");
        src.push_str(&")".repeat(400));
        let v = eval_ok(&src);
        assert!(matches!(v, Value::Int(407)), "got {v:?}");
    }

    /// A long but TERMINATING rewrite chain under the ceiling still works, so
    /// the bound rejects only what does not terminate.
    #[test]
    fn a_terminating_chain_under_the_ceiling_still_expands() {
        // step -> step2 -> plain code: three rewrites, far under 256.
        let v =
            eval_ok("(defmacro step (x) `(step2 ,x))\n(defmacro step2 (x) `(* ,x 3))\n(step 5)");
        assert!(matches!(v, Value::Int(15)), "got {v:?}");
    }

    /// The ceiling is adjustable — a generator may legitimately chain further
    /// — but there is no way to remove it.
    #[test]
    fn the_expansion_ceiling_is_configurable() {
        let forms = read_spanned("(defmacro forever (x) `(forever ,x))\n(forever 1)").unwrap();
        let mut i: Interpreter<NoHost> = Interpreter::new();
        install_primitives(&mut i);
        i.set_macro_expansion_limit(4);
        match i.eval_program(&forms, &mut NoHost).unwrap_err() {
            EvalError::MacroExpansionLimit { limit, .. } => assert_eq!(limit, 4),
            other => panic!("expected MacroExpansionLimit, got {other:?}"),
        }
    }

    #[test]
    fn user_macro_expands_and_evaluates() {
        let v = eval_ok(
            "(defmacro twice (x) `(* ,x 2))
             (twice 21)",
        );
        assert!(matches!(v, Value::Int(42)));
    }

    #[test]
    fn user_macro_definition_returns_nil() {
        let v = eval_ok("(defmacro inc (x) `(+ ,x 1))");
        assert!(matches!(v, Value::Nil));
    }

    #[test]
    fn user_macro_inside_define_body_expands() {
        // (define (f n) (inc n)) — the (inc n) call is rewritten to (+ n 1)
        // before define captures the body.
        let v = eval_ok(
            "(defmacro inc (x) `(+ ,x 1))
             (define (f n) (inc n))
             (f 41)",
        );
        assert!(matches!(v, Value::Int(42)));
    }

    #[test]
    fn user_macro_with_rest_args_splices() {
        let v = eval_ok(
            "(defmacro sum-all (&rest xs) `(+ ,@xs))
             (sum-all 1 2 3 4 5)",
        );
        assert!(matches!(v, Value::Int(15)));
    }

    #[test]
    fn nested_user_macros_compose() {
        let v = eval_ok(
            "(defmacro twice (x) `(* ,x 2))
             (defmacro quad (x) `(twice (twice ,x)))
             (quad 5)",
        );
        assert!(matches!(v, Value::Int(20)));
    }

    #[test]
    fn user_macro_can_expand_to_special_form() {
        // Macros can expand into special forms — `if`, `let`, `lambda`,
        // `define` are all reachable as expansion targets.
        let v = eval_ok(
            "(defmacro guard (test then) `(if ,test ,then 0))
             (guard #t 99)",
        );
        assert!(matches!(v, Value::Int(99)));
    }

    #[test]
    fn user_macro_redefined_replaces_prior_template() {
        let v = eval_ok(
            "(defmacro k () `1)
             (defmacro k () `2)
             (k)",
        );
        assert!(matches!(v, Value::Int(2)));
    }

    #[test]
    fn user_macro_unbound_template_var_errors() {
        // ,y refers to a name not bound in the macro's parameter list
        // and not defined in the surrounding scope. Under the
        // full-eval expander this surfaces as a proper unbound-symbol
        // error at expansion time, with the offending symbol in the
        // payload — strictly better than the legacy "compile" error.
        let mut i: Interpreter<NoHost> = Interpreter::new();
        install_primitives(&mut i);
        let forms = read_spanned("(defmacro bad (x) `(list ,y)) (bad 1)").unwrap();
        let err = i.eval_program(&forms, &mut NoHost).unwrap_err();
        match err {
            EvalError::UnboundSymbol { name, .. } => assert_eq!(&*name, "y"),
            other => panic!("expected UnboundSymbol, got {other:?}"),
        }
    }

    #[test]
    fn defpoint_template_keyword_registers_as_macro() {
        // `defpoint-template` is the typed-DSL spelling of `defmacro` —
        // the runtime should accept both.
        let v = eval_ok(
            "(defpoint-template double (x) `(* ,x 2))
             (double 7)",
        );
        assert!(matches!(v, Value::Int(14)));
    }

    #[test]
    fn defcheck_keyword_registers_as_macro() {
        let v = eval_ok(
            "(defcheck always-7 () `7)
             (always-7)",
        );
        assert!(matches!(v, Value::Int(7)));
    }

    #[test]
    fn macro_call_evaluated_with_runtime_arg() {
        // Macro arg is itself an expression — the substituted expression
        // is evaluated *after* expansion, so the arg's runtime value is
        // what reaches the expanded form.
        let v = eval_ok(
            "(defmacro double (x) `(+ ,x ,x))
             (define n 13)
             (double n)",
        );
        assert!(matches!(v, Value::Int(26)));
    }

    #[test]
    fn macro_persists_across_eval_program_calls() {
        // The expander state outlives a single eval_program call — REPL
        // semantics rely on this.
        let mut i: Interpreter<NoHost> = Interpreter::new();
        install_primitives(&mut i);
        let mut host = NoHost;
        let defs = read_spanned("(defmacro inc (x) `(+ ,x 1))").unwrap();
        i.eval_program(&defs, &mut host).unwrap();
        assert_eq!(i.expander().len(), 1);

        let call = read_spanned("(inc 41)").unwrap();
        let v = i.eval_program(&call, &mut host).unwrap();
        assert!(matches!(v, Value::Int(42)));
    }

    #[test]
    fn macro_expansion_inside_lambda_body() {
        let v = eval_ok(
            "(defmacro sq (x) `(* ,x ,x))
             ((lambda (n) (sq n)) 9)",
        );
        assert!(matches!(v, Value::Int(81)));
    }

    #[test]
    fn no_macros_registered_keeps_eval_program_a_passthrough() {
        // Sanity: with no macros registered, eval_program should still run
        // every existing test path correctly. Touching the same code as
        // the rest of the suite — this just asserts the optimization
        // we baked in (skip expand when expander is empty) didn't
        // accidentally drop forms.
        let v = eval_ok("(+ 1 2 3)");
        assert!(matches!(v, Value::Int(6)));
    }

    #[test]
    fn an_interrupt_halts_a_loop_from_another_thread_and_no_catch_sees_it() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut interp: Interpreter<NoHost> = Interpreter::new();
        install_primitives(&mut interp);
        let flag = Arc::new(AtomicBool::new(false));
        interp.set_interrupt(Arc::clone(&flag));
        assert!(!interp.interrupt().load(Ordering::Relaxed));
        let setter = Arc::clone(&flag);
        let t = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            setter.store(true, Ordering::Relaxed);
        });
        let src = "(define (spin n) (spin (+ n 1))) (try (spin 0) (catch (e) :caught))";
        let forms = read_spanned(src).unwrap();
        let r = interp.eval_program(&forms, &mut NoHost);
        t.join().unwrap();
        assert!(matches!(r, Err(EvalError::Halted)), "{r:?}");
        assert!(matches!(eval_ok("(+ 1 2)"), Value::Int(3)));
    }

    fn with_breach() -> Interpreter<NoHost> {
        let mut interp: Interpreter<NoHost> = Interpreter::new();
        install_primitives(&mut interp);
        crate::hof::install_hof(&mut interp);
        interp.register_fn(
            "breach",
            Arity::Exact(0),
            |_: &[Value], _: &mut NoHost, at| {
                Err(EvalError::fatal(
                    "breach",
                    "the frame does not grant it",
                    at,
                ))
            },
        );
        interp
    }

    #[test]
    fn no_catch_sees_a_fatal_error_on_the_walker() {
        for src in [
            "(try (breach) (catch (e) :caught))",
            "(try (try (breach) (catch (e) :inner)) (catch (e) :outer))",
            "(try (map (lambda (x) (breach)) (list 1 2)) (catch (e) :caught))",
            "(define (f) (breach)) (try (f) (catch (e) :caught))",
        ] {
            let mut interp = with_breach();
            let forms = read_spanned(src).unwrap();
            let r = interp.eval_program(&forms, &mut NoHost);
            assert!(
                matches!(&r, Err(EvalError::Fatal { kind, .. }) if &**kind == "breach"),
                "{src}: {r:?}"
            );
        }
        let mut interp = with_breach();
        let forms = read_spanned("(try (/ 1 0) (catch (e) :caught))").unwrap();
        let r = interp.eval_program(&forms, &mut NoHost);
        assert!(
            matches!(&r, Ok(Value::Keyword(k)) if &**k == "caught"),
            "{r:?}"
        );
    }

    #[test]
    fn only_halted_and_fatal_are_uncatchable() {
        let at = Span::synthetic();
        assert!(!EvalError::Halted.is_catchable());
        assert!(!EvalError::fatal("k", "m", at).is_catchable());
        assert!(EvalError::unbound("x", at).is_catchable());
        assert!(EvalError::native_fn("f", "r", at).is_catchable());
        assert!(EvalError::DivisionByZero { at }.is_catchable());
        assert_eq!(EvalError::fatal("k", "m", at).tag(), "fatal");
        assert_eq!(EvalError::fatal("k", "m", at).short_message(), "fatal k: m");
    }

    #[test]
    fn eval_top_form_drives_one_form_at_a_time() {
        let mut i: Interpreter<NoHost> = Interpreter::new();
        install_primitives(&mut i);
        let mut host = NoHost;
        let forms = read_spanned("(defmacro id (x) `,x) (id 42)").unwrap();

        // First form: registers, returns Nil.
        let r0 = i.eval_top_form(&forms[0], &mut host).unwrap();
        assert!(matches!(r0, Value::Nil));

        // Second form: macro expanded → 42.
        let r1 = i.eval_top_form(&forms[1], &mut host).unwrap();
        assert!(matches!(r1, Value::Int(42)));
    }

    // ── Full-eval macroexpansion power tests ──────────────────────
    //
    // These exercise the Racket/CL/Clojure-grade macro model: the
    // macro body is a regular Lisp program evaluated at expansion time
    // with full access to every primitive and library fn.

    use crate::install_full_stdlib_with;

    fn run_full(src: &str) -> Value {
        let mut i: Interpreter<NoHost> = Interpreter::new();
        install_full_stdlib_with(&mut i, &mut NoHost);
        let forms = read_spanned(src).unwrap();
        i.eval_program(&forms, &mut NoHost).unwrap()
    }

    #[test]
    fn macro_can_use_map_at_expansion_time() {
        // The macro body uses (map ...) at expansion time to transform
        // each arg into a different form. Result: a `(list ...)` whose
        // children are the squared symbols' representations.
        let v = run_full(
            "(defmacro double-each (&rest xs)
               `(list ,@(map (lambda (x) (* x 2)) xs)))
             (double-each 1 2 3 4 5)",
        );
        assert_eq!(format!("{v}"), "(2 4 6 8 10)");
    }

    #[test]
    fn macro_can_use_foldl_at_expansion_time() {
        // The expansion ITSELF is built by folding — the macro returns
        // a sum-of-args expression, but only after expansion-time
        // computation chooses the additive form.
        let v = run_full(
            "(defmacro static-sum (&rest xs)
               (foldl + 0 xs))
             (static-sum 1 2 3 4 5)",
        );
        assert!(matches!(v, Value::Int(15)));
    }

    #[test]
    fn macro_can_use_filter_at_expansion_time() {
        // Macro args arrive as source-form Values: literals stay
        // literals, but `(- 4)` is a List not a negative number.
        // Use direct negative literals so the filter sees integers.
        let v = run_full(
            "(defmacro sum-positives (&rest xs)
               `(+ ,@(filter positive? xs)))
             (sum-positives 1 -2 3 -4 5)",
        );
        // Filter to (1 3 5) at expansion → emit (+ 1 3 5) → 9.
        assert!(matches!(v, Value::Int(9)));
    }

    #[test]
    fn macro_can_recursively_emit_let_chain() {
        // (chain-let (a 1) (b 2) (c 3) body) →
        //   (let ((a 1)) (let ((b 2)) (let ((c 3)) body))).
        let v = run_full(
            "(defmacro chain-let (binding &rest more)
               (if (null? more)
                   `(let (,binding) #t)
                   `(let (,binding) (chain-let ,@more))))
             (chain-let (a 1) (b 2) (c 3))",
        );
        assert!(matches!(v, Value::Bool(true)));
    }

    #[test]
    fn macro_can_use_gensym_for_hygiene() {
        // The macro introduces a fresh local binding via gensym, so
        // no name collision risk.
        let v = run_full(
            "(defmacro swap-bind (init body)
               (let ((tmp (gensym \"tmp\")))
                 `(let ((,tmp ,init))
                    (+ ,tmp ,tmp))))
             (swap-bind 21 #t)",
        );
        assert!(matches!(v, Value::Int(42)));
    }

    #[test]
    fn macro_can_inspect_arg_shape() {
        // Detect whether the arg is a list and emit different code.
        let v = run_full(
            "(defmacro shape-aware (x)
               (if (list? x)
                   `(+ ,@x)         ;; sum the children
                   `,x))            ;; pass through scalars
             (+ (shape-aware (1 2 3)) (shape-aware 100))",
        );
        // (1 2 3) → 6; 100 → 100; total → 106.
        assert!(matches!(v, Value::Int(106)));
    }

    #[test]
    fn macro_can_call_user_helper_fn() {
        // Define a helper at top level; macro body calls it at expand.
        let v = run_full(
            "(define (square x) (* x x))
             (defmacro static-square (n) (square n))
             (static-square 7)",
        );
        assert!(matches!(v, Value::Int(49)));
    }

    #[test]
    fn macro_emitting_quoted_form_round_trips() {
        // A macro that produces a quoted constant — the (quote x)
        // representation must round-trip cleanly.
        let v = run_full(
            "(defmacro literal-list (&rest xs)
               `(quote ,xs))
             (literal-list a b c)",
        );
        let s = format!("{v}");
        assert!(s.contains('a') && s.contains('b') && s.contains('c'));
    }

    #[test]
    fn quasiquote_inside_quasiquote_in_macro_output_is_preserved() {
        // A macro that emits a quasiquote at runtime — the runtime
        // should see a quasiquote and evaluate it.
        let v = run_full(
            "(defmacro emit-qq (x) `(quasiquote (a (unquote ,x) c)))
             (let ((q (emit-qq 99))) q)",
        );
        // Result is the runtime-value (a 99 c).
        assert_eq!(format!("{v}"), "(a 99 c)");
    }

    #[test]
    fn macro_body_can_define_locals_and_dispatch() {
        // Macro body uses let + cond + map — full programmability.
        let v = run_full(
            "(defmacro classify-args (&rest xs)
               (let ((evens (filter even? xs))
                     (odds  (filter odd?  xs)))
                 `(list (list :evens ,@evens)
                        (list :odds  ,@odds))))
             (classify-args 1 2 3 4 5 6)",
        );
        let s = format!("{v}");
        assert!(s.contains(":evens 2 4 6"));
        assert!(s.contains(":odds 1 3 5"));
    }

    // ── Tail-call optimization tests ──────────────────────────────
    //
    // These prove the trampoline catches the standard tail positions:
    // direct self-recursion through `if`, mutual recursion, deep
    // recursion through `cond`, `let`-body, and `begin`. Without TCO,
    // each would stack-overflow at ~10k frames; with TCO they run in
    // bounded space.

    #[test]
    fn tco_self_recursion_via_if() {
        // Sum integers 1..n via accumulator. Tail call inside `if` else
        // branch. n=100_000 would overflow the default Rust stack
        // without TCO.
        let v = run_full(
            "(define (sum n acc)
               (if (= n 0)
                   acc
                   (sum (- n 1) (+ acc n))))
             (sum 100000 0)",
        );
        // n*(n+1)/2 = 5_000_050_000
        assert!(matches!(v, Value::Int(5_000_050_000)));
    }

    #[test]
    fn tco_mutual_recursion() {
        // Two closures call each other in tail position. Trampoline
        // must support the closure swap.
        let v = run_full(
            "(define (even-r? n) (if (= n 0) #t (odd-r? (- n 1))))
             (define (odd-r?  n) (if (= n 0) #f (even-r? (- n 1))))
             (even-r? 50000)",
        );
        assert!(matches!(v, Value::Bool(true)));
    }

    #[test]
    fn tco_via_cond_branch() {
        let v = run_full(
            "(define (countdown n)
               (cond
                 ((<= n 0) :done)
                 (else (countdown (- n 1)))))
             (countdown 50000)",
        );
        assert!(matches!(v, Value::Keyword(s) if &*s == "done"));
    }

    #[test]
    fn tco_via_let_body() {
        // Tail call inside the BODY of a `let`. Trampoline must respect
        // that the let frame is on env when entering the call.
        let v = run_full(
            "(define (loop-let n)
               (let ((m (- n 1)))
                 (if (<= n 0) :done (loop-let m))))
             (loop-let 50000)",
        );
        assert!(matches!(v, Value::Keyword(s) if &*s == "done"));
    }

    #[test]
    fn tco_via_begin_last_form() {
        let v = run_full(
            "(define (counter n)
               (begin
                 (+ 1 1)
                 (+ 2 2)
                 (if (<= n 0) :done (counter (- n 1)))))
             (counter 50000)",
        );
        assert!(matches!(v, Value::Keyword(s) if &*s == "done"));
    }

    #[test]
    fn tco_via_when_unless() {
        let v = run_full(
            "(define (drain n)
               (when (> n 0)
                 (drain (- n 1))))
             (drain 50000)",
        );
        // when's else branch returns nil; here recurses inside.
        assert!(matches!(v, Value::Nil));
    }

    #[test]
    fn tco_through_and_or_short_circuit_last() {
        // `and` returns the last value if all are truthy. The last form
        // is in tail position.
        let v = run_full(
            "(define (loop-and n)
               (and #t #t (if (<= n 0) :done (loop-and (- n 1)))))
             (loop-and 30000)",
        );
        assert!(matches!(v, Value::Keyword(s) if &*s == "done"));
    }

    #[test]
    fn non_tail_recursion_still_works_for_small_n() {
        // Non-tail recursion: (* n (fact (- n 1))) — the multiply
        // happens AFTER the recursive call returns, so it's not a tail
        // call. Should still work for moderate n via the regular stack.
        let v = run_full(
            "(define (fact n)
               (if (= n 0) 1 (* n (fact (- n 1)))))
             (fact 12)",
        );
        // 12! = 479_001_600
        assert!(matches!(v, Value::Int(479_001_600)));
    }

    // ── Structured errors / try / catch ────────────────────────────

    #[test]
    fn error_constructor_returns_error_value() {
        let v = run_full("(error :validation \"bad input\")");
        match v {
            Value::Error(e) => {
                assert_eq!(&*e.tag, "validation");
                assert_eq!(&*e.message, "bad input");
                assert!(e.data.is_empty());
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn ex_info_uses_default_tag() {
        let v = run_full("(ex-info \"validation failed\" (list :field \"email\" :code 42))");
        match v {
            Value::Error(e) => {
                assert_eq!(&*e.tag, "ex-info");
                assert_eq!(&*e.message, "validation failed");
                assert_eq!(e.data.len(), 2);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn error_predicate() {
        let v = run_full("(error? (error :x \"y\"))");
        assert!(matches!(v, Value::Bool(true)));
        let v = run_full("(error? 42)");
        assert!(matches!(v, Value::Bool(false)));
    }

    #[test]
    fn error_accessors() {
        let v = run_full(
            "(let ((e (ex-info \"oops\" (list :user-id 42))))
               (list (error-tag e) (error-message e) (error-data-get e :user-id)))",
        );
        assert_eq!(format!("{v}"), "(:ex-info \"oops\" 42)");
    }

    #[test]
    fn try_catches_thrown_error() {
        let v = run_full(
            "(try
               (throw (ex-info \"boom\" (list :code 500)))
               (catch (e)
                 (error-message e)))",
        );
        assert_eq!(format!("{v}"), "\"boom\"");
    }

    #[test]
    fn try_returns_body_value_when_no_throw() {
        let v = run_full(
            "(try
               (+ 1 2 3)
               (catch (e) :unreachable))",
        );
        assert!(matches!(v, Value::Int(6)));
    }

    #[test]
    fn try_catches_runtime_errors_too() {
        // Division by zero is a Rust-side EvalError, not a user throw.
        // The catch handler should still observe it (wrapped to
        // Value::Error with tag :division-by-zero).
        let v = run_full(
            "(try
               (/ 1 0)
               (catch (e) (error-tag e)))",
        );
        assert!(matches!(v, Value::Keyword(s) if &*s == "division-by-zero"));
    }

    #[test]
    fn try_catches_unbound_symbol_error() {
        let v = run_full(
            "(try
               undefined-var
               (catch (e) (error-tag e)))",
        );
        assert!(matches!(v, Value::Keyword(s) if &*s == "unbound-symbol"));
    }

    #[test]
    fn try_catches_arity_mismatch() {
        let v = run_full(
            "(try
               ((lambda (x y) (+ x y)) 1)
               (catch (e) (error-tag e)))",
        );
        assert!(matches!(v, Value::Keyword(s) if &*s == "arity-mismatch"));
    }

    #[test]
    fn nested_try_inner_handler_takes_precedence() {
        let v = run_full(
            "(try
               (try
                 (throw (ex-info \"inner\" ()))
                 (catch (e) :inner-caught))
               (catch (e) :outer-caught))",
        );
        assert!(matches!(v, Value::Keyword(s) if &*s == "inner-caught"));
    }

    #[test]
    fn outer_try_catches_when_handler_rethrows() {
        let v = run_full(
            "(try
               (try
                 (throw (ex-info \"first\" ()))
                 (catch (e) (throw (ex-info \"rethrown\" ()))))
               (catch (e) (error-message e)))",
        );
        assert_eq!(format!("{v}"), "\"rethrown\"");
    }

    #[test]
    fn throw_propagates_when_no_try() {
        // Without try, throw bubbles up as EvalError::User.
        let mut i: Interpreter<NoHost> = Interpreter::new();
        install_full_stdlib_with(&mut i, &mut NoHost);
        let forms = read_spanned("(throw (ex-info \"unhandled\" (list :code 99)))").unwrap();
        let err = i.eval_program(&forms, &mut NoHost).unwrap_err();
        match err {
            EvalError::User { value, .. } => match value {
                Value::Error(e) => {
                    assert_eq!(&*e.message, "unhandled");
                }
                other => panic!("{other:?}"),
            },
            other => panic!("{other:?}"),
        }
    }

    // ── macroexpand-1 / macroexpand introspection ─────────────────

    #[test]
    fn macroexpand_one_step() {
        let v = run_full(
            "(defmacro twice (x) `(* ,x 2))
             (macroexpand-1 '(twice 7))",
        );
        // Single step: (twice 7) → (* 7 2)
        assert_eq!(format!("{v}"), "(* 7 2)");
    }

    #[test]
    fn macroexpand_full_until_fixed_point() {
        let v = run_full(
            "(defmacro twice (x) `(* ,x 2))
             (defmacro quad (x) `(twice (twice ,x)))
             (macroexpand '(quad 5))",
        );
        // (quad 5) → (twice (twice 5)) → (twice (* 5 2)) → (* (* 5 2) 2)
        assert_eq!(format!("{v}"), "(* (* 5 2) 2)");
    }

    #[test]
    fn macroexpand_returns_unchanged_for_non_macro() {
        let v = run_full("(macroexpand-1 '(+ 1 2 3))");
        // + isn't a macro — passes through.
        assert_eq!(format!("{v}"), "(+ 1 2 3)");
    }

    #[test]
    fn macroexpand_one_does_not_recurse_into_children() {
        // Only the head is expanded one level. Inner macro calls remain.
        let v = run_full(
            "(defmacro twice (x) `(* ,x 2))
             (defmacro outer (x) `(list ,x))
             (macroexpand-1 '(outer (twice 3)))",
        );
        // (outer (twice 3)) → (list (twice 3))   — inner macro NOT expanded.
        assert_eq!(format!("{v}"), "(list (twice 3))");
    }

    #[test]
    fn macroexpand_recurses_into_children() {
        let v = run_full(
            "(defmacro twice (x) `(* ,x 2))
             (defmacro outer (x) `(list ,x))
             (macroexpand '(outer (twice 3)))",
        );
        // Full expansion expands inner: (list (* 3 2))
        assert_eq!(format!("{v}"), "(list (* 3 2))");
    }

    // ── Module system: provide / require / qualified names ────────

    fn run_with_modules(modules: &[(&str, &str)], src: &str) -> Value {
        use crate::module::MapLoader;
        let mut i: Interpreter<NoHost> = Interpreter::new();
        install_full_stdlib_with(&mut i, &mut NoHost);
        let mut loader = MapLoader::new();
        for (path, source) in modules {
            loader.insert(*path, *source);
        }
        i.set_loader(Arc::new(loader));
        let forms = read_spanned(src).unwrap();
        i.eval_program(&forms, &mut NoHost).unwrap()
    }

    fn run_with_modules_err(modules: &[(&str, &str)], src: &str) -> EvalError {
        use crate::module::MapLoader;
        let mut i: Interpreter<NoHost> = Interpreter::new();
        install_full_stdlib_with(&mut i, &mut NoHost);
        let mut loader = MapLoader::new();
        for (path, source) in modules {
            loader.insert(*path, *source);
        }
        i.set_loader(Arc::new(loader));
        let forms = read_spanned(src).unwrap();
        i.eval_program(&forms, &mut NoHost).unwrap_err()
    }

    #[test]
    fn require_with_explicit_alias_imports_qualified_names() {
        let v = run_with_modules(
            &[(
                "lib/math",
                "(define square (lambda (x) (* x x)))
                 (define cube (lambda (x) (* x x x)))
                 (provide square cube)",
            )],
            "(require \"lib/math\" :as math)
             (math/square 7)",
        );
        assert!(matches!(v, Value::Int(49)));
    }

    #[test]
    fn require_uses_path_as_default_alias() {
        let v = run_with_modules(
            &[(
                "lib/math",
                "(define double (lambda (x) (* x 2))) (provide double)",
            )],
            "(require \"lib/math\")
             (lib/math/double 21)",
        );
        // No explicit :as alias → bound under the path itself, so
        // `lib/math/double` is the qualified name.
        assert!(matches!(v, Value::Int(42)));
    }

    #[test]
    fn require_refer_imports_unqualified_names() {
        let v = run_with_modules(
            &[(
                "lib/math",
                "(define square (lambda (x) (* x x)))
                 (define cube (lambda (x) (* x x x)))
                 (provide square cube)",
            )],
            "(require \"lib/math\" :refer (square))
             (square 6)",
        );
        assert!(matches!(v, Value::Int(36)));
    }

    #[test]
    fn require_does_not_import_non_provided() {
        // `private` is defined but NOT provided — should not be
        // accessible from the importing module.
        let err = run_with_modules_err(
            &[(
                "lib/secret",
                "(define public 1)
                 (define private 2)
                 (provide public)",
            )],
            "(require \"lib/secret\" :as s)
             s/private",
        );
        match err {
            EvalError::UnboundSymbol { name, .. } => assert_eq!(&*name, "s/private"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn require_chain_a_imports_b() {
        let v = run_with_modules(
            &[
                (
                    "lib/util",
                    "(define inc1 (lambda (n) (+ n 1)))
                     (provide inc1)",
                ),
                (
                    "lib/wrapper",
                    "(require \"lib/util\" :as u)
                     (define inc2 (lambda (n) (u/inc1 (u/inc1 n))))
                     (provide inc2)",
                ),
            ],
            "(require \"lib/wrapper\" :as w)
             (w/inc2 10)",
        );
        assert!(matches!(v, Value::Int(12)));
    }

    #[test]
    fn require_module_not_found() {
        let err = run_with_modules_err(&[], "(require \"missing/module\")");
        // Surfaces as a Value::Error inside EvalError::User.
        match err {
            EvalError::User { value, .. } => match value {
                Value::Error(e) => {
                    assert_eq!(&*e.tag, "module-not-found");
                    assert!(e.message.contains("missing/module"));
                }
                other => panic!("{other:?}"),
            },
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn circular_require_detected() {
        let err = run_with_modules_err(
            &[
                ("a", "(require \"b\") (provide x) (define x 1)"),
                ("b", "(require \"a\") (provide y) (define y 2)"),
            ],
            "(require \"a\")",
        );
        match err {
            EvalError::User { value, .. } => match value {
                Value::Error(e) => assert_eq!(&*e.tag, "circular-require"),
                other => panic!("{other:?}"),
            },
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn provide_at_top_level_errors() {
        // Without being inside a require, (provide ...) is meaningless.
        let mut i: Interpreter<NoHost> = Interpreter::new();
        install_full_stdlib_with(&mut i, &mut NoHost);
        let forms = read_spanned("(provide x)").unwrap();
        let err = i.eval_program(&forms, &mut NoHost).unwrap_err();
        assert!(matches!(err, EvalError::BadSpecialForm { form, .. } if &*form == "provide"));
    }

    #[test]
    fn require_refer_unknown_name_errors() {
        let err = run_with_modules_err(
            &[(
                "lib/math",
                "(define square (lambda (x) (* x x))) (provide square)",
            )],
            "(require \"lib/math\" :refer (square cube))",
        );
        match err {
            EvalError::User { value, .. } => match value {
                Value::Error(e) => {
                    assert!(matches!(&*e.tag, "not-defined" | "not-exported"));
                }
                other => panic!("{other:?}"),
            },
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn require_caches_module_load_once() {
        let v = run_with_modules(
            &[("lib/foo", "(define x 42) (provide x)")],
            "(require \"lib/foo\" :as a)
             (require \"lib/foo\" :as b)
             (+ a/x b/x)",
        );
        // Both alias to the same cached module.
        assert!(matches!(v, Value::Int(84)));
    }

    // ---- macro-phase seal ------------------------------------------
    //
    // Measured before this landed: `(define *g* 0)` `(defmacro leak ()
    // (set! *g* 99))` `(leak)` `*g*` returned Int(99) — a macro body wrote
    // the interpreter's globals, and the runtime program could read it.
    // The mechanism was that `Env::set` takes `&self` and mutates through
    // `Arc`-shared frames, so cloning the env shared them.

    #[test]
    fn macro_body_cannot_set_a_global() {
        let mut interp = Interpreter::new();
        install_primitives(&mut interp);
        let src = "(define *g* 0) (defmacro leak () (set! *g* 99)) (leak)";
        let forms = tatara_lisp::read_spanned(src).expect("parse");
        let err = interp
            .eval_program(&forms, &mut ())
            .expect_err("a macro must not be able to set! a global");
        let msg = format!("{err}");
        assert!(
            msg.contains("sealed") || msg.contains("cannot `set!`"),
            "expected a sealed-write diagnostic, got: {msg}"
        );
    }

    #[test]
    fn the_global_is_actually_unchanged_after_a_refused_macro_set() {
        let mut interp = Interpreter::new();
        install_primitives(&mut interp);
        let forms = tatara_lisp::read_spanned("(define *g* 0) (defmacro leak () (set! *g* 99))")
            .expect("parse");
        interp.eval_program(&forms, &mut ()).expect("setup");
        // The expansion fails; the global must still read 0.
        let call = tatara_lisp::read_spanned("(leak)").expect("parse");
        let _ = interp.eval_program(&call, &mut ());
        let read = tatara_lisp::read_spanned("*g*").expect("parse");
        let v = interp.eval_program(&read, &mut ()).expect("read *g*");
        assert!(
            matches!(v, Value::Int(0)),
            "global was mutated by a macro body despite the seal: {v:?}"
        );
    }

    /// Anti-vacuity: the seal must not break ORDINARY `set!`. If it did,
    /// the tests above would pass for the wrong reason.
    #[test]
    fn ordinary_set_still_works_at_runtime() {
        let mut interp = Interpreter::new();
        install_primitives(&mut interp);
        let forms = tatara_lisp::read_spanned("(define x 1) (set! x 42) x").expect("parse");
        let v = interp.eval_program(&forms, &mut ()).expect("runtime set!");
        assert!(matches!(v, Value::Int(42)), "got {v:?}");
    }

    /// A macro body may still `define` and `set!` its OWN locals — the
    /// seal only blocks reaching outward.
    #[test]
    fn macro_body_can_mutate_its_own_locals() {
        let mut interp = Interpreter::new();
        install_primitives(&mut interp);
        let src = "(defmacro m () (begin (define n 1) (set! n 2) n)) (m)";
        let forms = tatara_lisp::read_spanned(src).expect("parse");
        let v = interp
            .eval_program(&forms, &mut ())
            .expect("a macro must be able to mutate its own locals");
        assert!(matches!(v, Value::Int(2)), "got {v:?}");
    }
}
