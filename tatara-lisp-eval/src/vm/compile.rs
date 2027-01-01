//! Compiler — `Spanned` → `Chunk`.
//!
//! Single-pass post-macro-expansion walk. The eval crate's existing
//! `SpannedExpander` is run BEFORE this compiler sees the form, so
//! macros are already gone. Special forms are recognized by head
//! symbol; lambdas register a `CompiledFn` in the chunk's `fn_table`
//! and emit `MakeClosure(idx)`. Everything else lowers to `LoadGlobal
//! + Call(arity)` (or `TailCall` in tail position).
//!
//! Closure capture (upvalues): the compiler maintains a STACK of
//! per-function compilers. Name resolution walks the stack:
//!
//!   1. Innermost function's lexical scopes → `LoadLocal(idx)`.
//!   2. An outer function's lexical scopes → record the binding as a
//!      capture in every function between the discovery point and the
//!      innermost; emit `LoadCaptured(idx)` in the innermost. The
//!      VM populates the captures array at `MakeClosure` time by
//!      reading the parent frame's locals (or its captures, when the
//!      chain spans multiple functions).
//!   3. Not found anywhere → `LoadGlobal(name_idx)`.
//!
//! This is the canonical Lua-style upvalue scheme adapted for our
//! immutable-locals model: each captured slot is a snapshot taken
//! when the inner closure is built. `set!` on a captured name
//! writes through `StoreCaptured`, mutating the closure's own copy
//! (no shared upvalue cells in Phase 3 — we add those if the use
//! case demands it).

use std::sync::Arc;

use tatara_lisp::{Atom, Span, Spanned, SpannedForm};
use thiserror::Error;

use super::chunk::{CaptureSource, Chunk, CompiledFn};
use super::op::{Arith, Op};
use crate::value::Value;

#[derive(Debug, Error)]
pub enum CompileError {
    #[error("at {at}: {message}")]
    Bad { at: Span, message: String },
}

impl CompileError {
    fn bad(at: Span, message: impl Into<String>) -> Self {
        Self::Bad {
            at,
            message: message.into(),
        }
    }
}

/// Compile a sequence of top-level forms (the program) into a `Chunk`.
pub fn compile_program(forms: &[Spanned]) -> Result<Chunk, CompileError> {
    let mut chunk = Chunk::default();
    let mut compiler = Compiler::new(&mut chunk);
    compiler.compile_top(forms)?;
    Ok(chunk)
}

/// Special-form names the VM compiler doesn't natively handle —
/// they're routed to the tree-walker via `Op::EvalSexp` so the VM
/// stays drop-in compatible with every program the tree-walker
/// accepts. Add an entry here when you want a form to fall back
/// (typical for forms that mutate the interpreter state in ways
/// the VM frame model doesn't track yet).
/// Does the VM defer this head symbol to the tree-walker?
///
/// Derived from `SpecialForm::vm_disposition`, which is the single
/// declaration of VM coverage. A symbol that is not a special form at all
/// answers `false` and is compiled as an ordinary call, which is correct.
fn is_vm_fallback(name: &str) -> bool {
    matches!(
        crate::special::SpecialForm::from_symbol(name).map(|f| f.vm_disposition()),
        Some(crate::special::VmDisposition::Fallback)
    )
}

/// The original module-system fallback set, retained as documentation.
///
/// No longer consulted at compile time — `is_vm_fallback` derives the answer
/// — but `documented_fallback_list_is_a_subset_of_the_derived_set` asserts it
/// remains a subset, so this comment and the code cannot drift apart
/// silently.
///
/// `#[cfg(test)]` because that assertion is its only consumer. Without it the
/// build reports a dead constant, and a standing warning next to a doc
/// comment describing a gate reads as *the gate is gone* — which it is not.
#[cfg(test)]
const VM_FALLBACK_FORMS: &[&str] = &[
    // Module-system forms — need &mut Interpreter access for loader,
    // module registry, current-module state.
    "require",
    "provide",
    // Lazy / runtime metaprogramming.
    "delay",
    "eval",
    "macroexpand",
    "macroexpand-1",
];

fn collect_body_defines<'f>(body: &'f [Spanned], out: &mut Vec<&'f str>) {
    for form in body {
        let Some(items) = form.as_list() else {
            continue;
        };
        match items.first().and_then(Spanned::as_symbol) {
            Some("begin") => collect_body_defines(&items[1..], out),
            Some("define") if items.len() >= 3 => {
                let name = match &items[1].form {
                    SpannedForm::Atom(Atom::Symbol(name)) => Some(name.as_str()),
                    SpannedForm::List(head) => head.first().and_then(Spanned::as_symbol),
                    _ => None,
                };
                out.extend(name);
            }
            _ => {}
        }
    }
}

/// One lexical scope (a `let` body or a function's param list).
#[derive(Debug, Default, Clone)]
struct Scope {
    bindings: Vec<(Arc<str>, usize)>,
    pending: Vec<(Arc<str>, usize)>,
}

/// Per-function compiler state. The outer `Compiler` owns a stack of
/// these — one per nested function being compiled.
#[derive(Debug, Default)]
struct FnCompiler {
    /// Function bytecode being assembled.
    ops: Vec<Op>,
    /// Span per op (parallel to `ops`).
    spans: Vec<Span>,
    /// Stack of lexical scopes within this function.
    scopes: Vec<Scope>,
    /// Highest-water-mark for locals (param count + max simultaneous lets).
    locals_count: usize,
    /// Param count of this function. Local indices 0..params_count
    /// are params; new bindings come after.
    params_count: usize,
    /// Next free local slot — bumped by `alloc_local`.
    next_local: usize,
    /// Free variables this function captures from enclosing scopes.
    /// Each entry: (name, source). `source` says where to pull the
    /// value from in the parent frame at MakeClosure time.
    captures: Vec<(Arc<str>, CaptureSource)>,
}

impl FnCompiler {
    fn new() -> Self {
        Self {
            scopes: vec![Scope::default()],
            ..Default::default()
        }
    }

    /// Resolve a name within THIS function's scopes only. Returns
    /// the local slot index, or `None`.
    fn resolve_in_scopes(&self, name: &str) -> Option<usize> {
        for scope in self.scopes.iter().rev() {
            for (n, idx) in scope.bindings.iter().rev() {
                if &**n == name {
                    return Some(*idx);
                }
            }
        }
        None
    }

    fn resolve_for_capture(&self, name: &str) -> Option<usize> {
        for scope in self.scopes.iter().rev() {
            let found = scope
                .bindings
                .iter()
                .rev()
                .chain(scope.pending.iter())
                .find(|(n, _)| &**n == name);
            if let Some((_, idx)) = found {
                return Some(*idx);
            }
        }
        None
    }

    /// Find an existing capture entry for `name`, or add a fresh one
    /// at the end. Returns the index in `captures` (which is also
    /// the index `LoadCaptured` will reference).
    fn intern_capture(&mut self, name: &Arc<str>, source: CaptureSource) -> usize {
        for (i, (n, src)) in self.captures.iter().enumerate() {
            if &**n == &**name && *src == source {
                return i;
            }
        }
        let idx = self.captures.len();
        self.captures.push((name.clone(), source));
        idx
    }
}

/// Outer compiler — owns the chunk + a stack of in-flight function
/// compilers. The "current" function is `fn_stack.last()`. Lambda
/// compilation pushes a new `FnCompiler`, compiles its body, pops it,
/// stores the result in `chunk.fn_table`, and emits MakeClosure in
/// the now-current outer function.
pub struct Compiler<'a> {
    pub(super) chunk: &'a mut Chunk,
    fn_stack: Vec<FnCompiler>,
}

impl<'a> Compiler<'a> {
    pub fn new(chunk: &'a mut Chunk) -> Self {
        Self {
            chunk,
            fn_stack: vec![FnCompiler::new()],
        }
    }

    fn current(&self) -> &FnCompiler {
        self.fn_stack
            .last()
            .expect("at least one function on stack")
    }

    fn current_mut(&mut self) -> &mut FnCompiler {
        self.fn_stack
            .last_mut()
            .expect("at least one function on stack")
    }

    fn compile_top(&mut self, forms: &[Spanned]) -> Result<(), CompileError> {
        if forms.is_empty() {
            self.emit_op(Op::Nil, Span::synthetic());
        } else {
            let last = forms.len() - 1;
            for (i, form) in forms.iter().enumerate() {
                self.compile_form(form, /*tail=*/ i == last)?;
                if i != last {
                    self.emit_op(Op::Pop, form.span);
                }
            }
        }
        self.emit_op(Op::Halt, Span::synthetic());

        // Snapshot the top-level fn into chunk.top.
        let top = self.fn_stack.pop().expect("top fn on stack");
        self.chunk.top = Arc::new(CompiledFn {
            params: Vec::new(),
            rest: None,
            locals: top.locals_count,
            captures: Vec::new(),
            ops: top.ops,
            spans: top.spans,
            source_span: Span::synthetic(),
            source_body: Vec::new(),
            name: None,
            fused: std::sync::OnceLock::new(),
        });
        Ok(())
    }

    /// Compile ONE form. `tail` indicates that the form's value
    /// becomes the function's return value, enabling `TailCall` for
    /// closure applications in tail position.
    fn compile_form(&mut self, form: &Spanned, tail: bool) -> Result<(), CompileError> {
        match &form.form {
            SpannedForm::Nil => self.emit_op(Op::Nil, form.span),
            SpannedForm::Atom(a) => self.compile_atom(a, form.span)?,
            SpannedForm::List(items) if items.is_empty() => {
                self.emit_op(Op::Nil, form.span);
            }
            SpannedForm::List(items) => self.compile_list(items, form.span, tail)?,
            SpannedForm::Quote(inner) => {
                let v = crate::code::spanned_to_value(inner);
                self.emit_const(v, form.span);
            }
            SpannedForm::Quasiquote(inner) => {
                // Native quasi-quote: walk the body and emit code
                // that constructs the partially-evaluated form. Free
                // references inside `,expr` and `,@expr` resolve
                // through the normal locals / captures / globals path,
                // so `(let ((x 1)) `(a ,x))` works correctly — unlike
                // the EvalSexp fallback which only saw globals.
                self.compile_quasiquote(inner, form.span)?;
            }
            SpannedForm::Unquote(_) | SpannedForm::UnquoteSplice(_) => {
                // Top-level `,expr` / `,@expr` outside any quasi-quote
                // is a structural error — the reader / expander
                // shouldn't have produced it, but if it did we
                // surface a clear message rather than silently
                // ignoring.
                return Err(CompileError::bad(
                    form.span,
                    "unquote / unquote-splice only valid inside quasi-quote",
                ));
            }
        }
        Ok(())
    }

    /// Stash `form` in the const pool as a `Value::Sexp` carrying the
    /// span so the runtime can dispatch it through the tree-walker.
    fn emit_eval_sexp(&mut self, form: &Spanned) {
        let sexp = form.to_sexp();
        let idx = self.chunk.consts.push(Value::sexp(sexp, form.span));
        self.emit_op(Op::EvalSexp(idx), form.span);
    }

    /// Compile a quasi-quote body — the form inside ``…`` syntax.
    ///
    /// Atoms / nil → constants. `,expr` → compile expr (so it
    /// evaluates and pushes its value). `,@expr` outside a list is a
    /// structural error (matches the tree-walker's behavior). Lists
    /// without splice points become `MakeList(N)` over compiled
    /// items. Lists with splice points are split on the splices and
    /// glued together with native `append`. A nested quote form builds
    /// the list the tree-walker's `quasiquote_eval` builds, and only an
    /// unquote at the outermost level is compiled as code.
    fn compile_quasiquote(&mut self, form: &Spanned, qq_span: Span) -> Result<(), CompileError> {
        self.compile_quasiquote_at(form, 0, qq_span)
    }

    fn compile_quasiquote_head(
        &mut self,
        head: &str,
        inner: &Spanned,
        level: usize,
        span: Span,
        qq_span: Span,
    ) -> Result<(), CompileError> {
        self.emit_const(Value::Symbol(crate::interner::intern(head)), span);
        self.compile_quasiquote_at(inner, level, qq_span)?;
        self.emit_op(Op::MakeList(2), span);
        Ok(())
    }

    fn compile_quasiquote_at(
        &mut self,
        form: &Spanned,
        level: usize,
        qq_span: Span,
    ) -> Result<(), CompileError> {
        use crate::code::{QUASIQUOTE, QUOTE, UNQUOTE, UNQUOTE_SPLICE};
        match &form.form {
            // Top-level unquote — evaluate the inner expression and
            // push its value (single element).
            SpannedForm::Unquote(inner) if level == 0 => {
                self.compile_form(inner, /*tail=*/ false)
            }
            SpannedForm::UnquoteSplice(_) if level == 0 => Err(CompileError::bad(
                form.span,
                "`,@` only valid directly inside a quasi-quoted list",
            )),
            SpannedForm::Unquote(inner) => {
                self.compile_quasiquote_head(UNQUOTE, inner, level - 1, form.span, qq_span)
            }
            SpannedForm::UnquoteSplice(inner) => {
                self.compile_quasiquote_head(UNQUOTE_SPLICE, inner, level - 1, form.span, qq_span)
            }
            SpannedForm::Quasiquote(inner) => {
                self.compile_quasiquote_head(QUASIQUOTE, inner, level + 1, form.span, qq_span)
            }
            SpannedForm::Quote(inner) => {
                self.compile_quasiquote_head(QUOTE, inner, level, form.span, qq_span)
            }
            SpannedForm::Nil => {
                self.emit_op(Op::Nil, form.span);
                Ok(())
            }
            SpannedForm::Atom(a) => {
                // Symbols become Value::Symbol; other atoms preserve
                // their runtime shape. Mirror `quasiquote_eval` in
                // eval.rs so behavior is identical.
                let v = match a {
                    Atom::Symbol(s) => Value::Symbol(crate::interner::intern(s.as_str())),
                    Atom::Keyword(s) => Value::Keyword(crate::interner::intern(s.as_str())),
                    Atom::Str(s) => Value::Str(Arc::from(s.as_str())),
                    Atom::Int(n) => Value::Int(*n),
                    Atom::Float(n) => Value::Float(*n),
                    Atom::Bool(b) => Value::Bool(*b),
                };
                self.emit_const(v, form.span);
                Ok(())
            }
            SpannedForm::List(items) if items.is_empty() => {
                self.emit_op(Op::Nil, form.span);
                Ok(())
            }
            SpannedForm::List(items) => self.compile_qq_list(items, level, form.span, qq_span),
        }
    }

    /// Compile a list inside a quasi-quote. Splits on `,@expr` splice
    /// points: literal-segment lists are emitted via `MakeList(K)`,
    /// splice expressions are compiled directly (must yield a list),
    /// and the segments are concatenated with native `append`. When
    /// there are no splice points, emits a single `MakeList(N)`.
    fn compile_qq_list(
        &mut self,
        items: &[Spanned],
        level: usize,
        list_span: Span,
        qq_span: Span,
    ) -> Result<(), CompileError> {
        // Fast path: no splices anywhere — single MakeList.
        let has_splice = level == 0
            && items
                .iter()
                .any(|it| matches!(&it.form, SpannedForm::UnquoteSplice(_)));
        if !has_splice {
            for item in items {
                self.compile_quasiquote_at(item, level, qq_span)?;
            }
            self.emit_op(Op::MakeList(items.len()), list_span);
            return Ok(());
        }

        // Splice path: build segments and append them. Walk the
        // items; collect runs of non-splice items into segments
        // (one MakeList each), interleave with splice expressions
        // (each pushes a list). Then call (append seg1 seg2 ...).
        // Emit the `append` callable first so when all segments are
        // pushed, the stack ordering matches Op::Call's expectation.
        let name_idx = self.chunk.names.intern("append");
        self.emit_op(Op::LoadGlobal(name_idx), list_span);

        let mut seg: Vec<&Spanned> = Vec::new();
        let mut seg_count: usize = 0;

        // Helper closure-style — emit the accumulated literal segment
        // as a MakeList and reset the buffer.
        let emit_segment = |this: &mut Self, seg: &mut Vec<&Spanned>| -> Result<(), CompileError> {
            let n = seg.len();
            if n == 0 {
                return Ok(());
            }
            for s in seg.iter() {
                this.compile_quasiquote(s, qq_span)?;
            }
            this.emit_op(Op::MakeList(n), list_span);
            seg.clear();
            Ok(())
        };

        for item in items {
            if let SpannedForm::UnquoteSplice(inner) = &item.form {
                // Flush pending literal segment.
                if !seg.is_empty() {
                    emit_segment(self, &mut seg)?;
                    seg_count += 1;
                }
                // Compile the splice expression — must yield a list at runtime.
                self.compile_form(inner, /*tail=*/ false)?;
                seg_count += 1;
            } else {
                seg.push(item);
            }
        }
        if !seg.is_empty() {
            emit_segment(self, &mut seg)?;
            seg_count += 1;
        }

        // Glue with append.
        self.emit_op(Op::Call(seg_count), list_span);
        Ok(())
    }

    fn compile_atom(&mut self, a: &Atom, span: Span) -> Result<(), CompileError> {
        match a {
            Atom::Bool(true) => self.emit_op(Op::True, span),
            Atom::Bool(false) => self.emit_op(Op::False, span),
            Atom::Int(n) => self.emit_op(Op::Int(*n), span),
            Atom::Float(n) => {
                let idx = self.chunk.consts.push(Value::Float(*n));
                self.emit_op(Op::Const(idx), span);
            }
            Atom::Str(s) => {
                let idx = self.chunk.consts.push(Value::Str(Arc::from(s.as_str())));
                self.emit_op(Op::Const(idx), span);
            }
            Atom::Keyword(s) => {
                let idx = self
                    .chunk
                    .consts
                    .push(Value::Keyword(crate::interner::intern(s.as_str())));
                self.emit_op(Op::Const(idx), span);
            }
            Atom::Symbol(name) => {
                self.emit_load_name(name, span);
            }
        }
        Ok(())
    }

    /// Resolve a name reference and emit the appropriate Load op.
    /// Walks the function stack: own scopes → captured (recording the
    /// chain in every intermediate function's `captures`) → global.
    fn emit_load_name(&mut self, name: &str, span: Span) {
        if let Some(local_idx) = self.current().resolve_in_scopes(name) {
            self.emit_op(Op::LoadLocal(local_idx), span);
            return;
        }
        // Check outer functions.
        let depth = self.fn_stack.len();
        if depth >= 2 {
            for outer_idx in (0..depth - 1).rev() {
                if let Some(parent_local) = self.fn_stack[outer_idx].resolve_for_capture(name) {
                    // Found in fn_stack[outer_idx]. Record a capture
                    // chain in every function between outer_idx + 1
                    // and the current function (depth - 1).
                    let captured_idx = self.register_capture_chain(
                        Arc::from(name),
                        outer_idx,
                        CaptureSource::Local(parent_local),
                    );
                    self.emit_op(Op::LoadCaptured(captured_idx), span);
                    return;
                }
                // Also check whether the outer fn has THIS name as
                // one of ITS captures already — chained closures.
                let already = self.fn_stack[outer_idx]
                    .captures
                    .iter()
                    .position(|(n, _)| &**n == name);
                if let Some(parent_capture_idx) = already {
                    let captured_idx = self.register_capture_chain(
                        Arc::from(name),
                        outer_idx,
                        CaptureSource::Captured(parent_capture_idx),
                    );
                    self.emit_op(Op::LoadCaptured(captured_idx), span);
                    return;
                }
            }
        }
        // Fall through to global.
        let name_idx = self.chunk.names.intern(name);
        self.emit_op(Op::LoadGlobal(name_idx), span);
    }

    /// Mirror of `emit_load_name` for `set!` — emits a Store op.
    fn emit_store_name(&mut self, name: &str, span: Span) {
        if let Some(local_idx) = self.current().resolve_in_scopes(name) {
            self.emit_op(Op::StoreLocal(local_idx), span);
            return;
        }
        let depth = self.fn_stack.len();
        if depth >= 2 {
            for outer_idx in (0..depth - 1).rev() {
                if let Some(parent_local) = self.fn_stack[outer_idx].resolve_for_capture(name) {
                    let captured_idx = self.register_capture_chain(
                        Arc::from(name),
                        outer_idx,
                        CaptureSource::Local(parent_local),
                    );
                    self.emit_op(Op::StoreCaptured(captured_idx), span);
                    return;
                }
                let already = self.fn_stack[outer_idx]
                    .captures
                    .iter()
                    .position(|(n, _)| &**n == name);
                if let Some(parent_capture_idx) = already {
                    let captured_idx = self.register_capture_chain(
                        Arc::from(name),
                        outer_idx,
                        CaptureSource::Captured(parent_capture_idx),
                    );
                    self.emit_op(Op::StoreCaptured(captured_idx), span);
                    return;
                }
            }
        }
        let name_idx = self.chunk.names.intern(name);
        self.emit_op(Op::StoreGlobal(name_idx), span);
    }

    /// Walk from the depth where the binding was found up to the
    /// current function, registering captures in each intermediate
    /// function. Returns the captured-index in the CURRENT (innermost)
    /// function.
    fn register_capture_chain(
        &mut self,
        name: Arc<str>,
        found_at: usize,
        first_source: CaptureSource,
    ) -> usize {
        let mut source = first_source;
        // Iterate from `found_at + 1` (the function ABOVE the one
        // where we found it) to the current function (depth - 1).
        let depth = self.fn_stack.len();
        let mut idx_in_outer = 0usize;
        for fn_idx in (found_at + 1)..depth {
            idx_in_outer = self.fn_stack[fn_idx].intern_capture(&name, source);
            // Next loop iteration sees the binding as captured in
            // fn_stack[fn_idx], so source should reference THAT
            // function's captures slot.
            source = CaptureSource::Captured(idx_in_outer);
        }
        idx_in_outer
    }

    fn compile_list(
        &mut self,
        items: &[Spanned],
        span: Span,
        tail: bool,
    ) -> Result<(), CompileError> {
        let head = items[0].as_symbol();
        match head {
            Some("quote") => {
                if items.len() != 2 {
                    return Err(CompileError::bad(span, "(quote x): expected one arg"));
                }
                let v = crate::code::spanned_to_value(&items[1]);
                self.emit_const(v, span);
                Ok(())
            }
            Some("if") => self.compile_if(items, span, tail),
            Some("begin") => self.compile_begin(&items[1..], span, tail),
            Some("define") => self.compile_define(items, span),
            Some("let") => self.compile_let(items, span, tail),
            Some("lambda") => self.compile_lambda(items, span),
            Some("set!") => self.compile_set(items, span),
            Some("and") => self.compile_and(&items[1..], span, tail),
            Some("or") => self.compile_or(&items[1..], span, tail),
            Some("not") => self.compile_not(items, span),
            Some("try") => self.compile_try(items, span, tail),
            // Forms the VM doesn't natively compile — fall back to
            // the tree-walker via EvalSexp. Keeps the VM drop-in
            // compatible with every program the tree-walker accepts.
            //
            // The predicate is DERIVED from `SpecialForm::vm_disposition`
            // rather than from a hand-maintained list, so a recognized form
            // can never reach the wildcard below and miscompile into a call
            // to an unbound global. `VM_FALLBACK_FORMS` is retained only as
            // documentation of the original module-system set and is
            // asserted to be a subset — see `vm_covers_every_special_form`.
            // ── Derived forms: DESUGARED, not deferred ───────────────
            // Each expands exactly into forms the VM lowers natively, so the
            // expansion inherits correct local scoping, tail position and
            // parking. Routing them through EvalSexp instead produced
            // `unbound symbol` for any of them that touched a local — see the
            // desugar helpers' header.
            Some("when") => {
                let f = Self::desugar_when(items, span)?;
                self.compile_form(&f, tail)
            }
            Some("unless") => {
                let f = Self::desugar_unless(items, span)?;
                self.compile_form(&f, tail)
            }
            Some("cond") => {
                let f = Self::desugar_cond(items, span)?;
                self.compile_form(&f, tail)
            }
            Some("let*") => {
                let f = Self::desugar_let_star(items, span)?;
                self.compile_form(&f, tail)
            }
            Some("letrec") => {
                let f = Self::desugar_letrec(items, span)?;
                self.compile_form(&f, tail)
            }
            Some(name) if is_vm_fallback(name) => {
                let form = Spanned::new(span, SpannedForm::List(items.to_vec()));
                self.emit_eval_sexp(&form);
                Ok(())
            }
            _ => self.compile_call(items, span, tail),
        }
    }

    // ── Desugaring the derived forms ──────────────────────────────
    //
    // ★ WHY THESE ARE DESUGARED RATHER THAN LEFT AS FALLBACKS.
    //
    // `cond`/`when`/`unless`/`let*` routed to `Op::EvalSexp`, which calls
    // `interp.eval_spanned` with the INTERPRETER's environment. A VM local
    // lives in the value stack at `locals_base` and is invisible to that
    // environment — so any of these forms referring to a local resolved to
    // `unbound symbol` on the VM while the tree-walker answered correctly.
    //
    // That is not a missing optimisation, it is a WRONG ANSWER, and it hit the
    // most ordinary shape in the language: a `cond` inside a `let` or a
    // function body. Zero of the then-58 parity cases exercised a fallback form
    // with a local in scope, which is exactly why the whole class read green.
    //
    // Desugaring is the right fix rather than teaching `EvalSexp` about locals:
    // these forms are DERIVED — each has an exact expansion into `if` / `let` /
    // `begin`, which the VM already lowers natively — so the expansion inherits
    // correct scoping, tail position and parking for free. Teaching the
    // fallback to materialise a frame into an environment would add a second
    // scoping mechanism that must then agree with the first.

    /// A synthesised symbol form at `span`.
    fn sym(name: &str, span: Span) -> Spanned {
        Spanned::new(
            span,
            SpannedForm::Atom(tatara_lisp::Atom::Symbol(name.to_string())),
        )
    }

    /// `(begin body...)`, or the single form when there is exactly one, or
    /// `nil` when the body is empty.
    ///
    /// Collapsing the one-form case matters for TAIL POSITION: wrapping a lone
    /// tail expression in a `begin` must not cost it its tail call, and the
    /// simplest way to guarantee that is not to wrap it.
    fn body_form(body: &[Spanned], span: Span) -> Spanned {
        match body.len() {
            0 => Spanned::new(span, SpannedForm::Nil),
            1 => body[0].clone(),
            _ => {
                let mut items = Vec::with_capacity(body.len() + 1);
                items.push(Self::sym("begin", span));
                items.extend(body.iter().cloned());
                Spanned::new(span, SpannedForm::List(items))
            }
        }
    }

    /// `(when c body...)` => `(if c <body> nil)`.
    fn desugar_when(items: &[Spanned], span: Span) -> Result<Spanned, CompileError> {
        if items.len() < 2 {
            return Err(CompileError::bad(
                span,
                "(when cond body...): missing condition",
            ));
        }
        Ok(Spanned::new(
            span,
            SpannedForm::List(vec![
                Self::sym("if", span),
                items[1].clone(),
                Self::body_form(&items[2..], span),
                Spanned::new(span, SpannedForm::Nil),
            ]),
        ))
    }

    /// `(unless c body...)` => `(if c nil <body>)`.
    fn desugar_unless(items: &[Spanned], span: Span) -> Result<Spanned, CompileError> {
        if items.len() < 2 {
            return Err(CompileError::bad(
                span,
                "(unless cond body...): missing condition",
            ));
        }
        Ok(Spanned::new(
            span,
            SpannedForm::List(vec![
                Self::sym("if", span),
                items[1].clone(),
                Spanned::new(span, SpannedForm::Nil),
                Self::body_form(&items[2..], span),
            ]),
        ))
    }

    /// `(cond (c1 e1...) (else e...))` => right-nested `if`.
    ///
    /// `else` is recognised as a clause head, matching the tree-walker. A cond
    /// with no matching clause and no else yields nil — also matching.
    fn desugar_cond(items: &[Spanned], span: Span) -> Result<Spanned, CompileError> {
        // Build from the tail backwards so the nesting comes out right.
        let mut out = Spanned::new(span, SpannedForm::Nil);
        for clause in items[1..].iter().rev() {
            let parts = clause.as_list().ok_or_else(|| {
                CompileError::bad(clause.span, "cond: each clause must be a list")
            })?;
            if parts.is_empty() {
                return Err(CompileError::bad(clause.span, "cond: empty clause"));
            }
            let test = &parts[0];
            let body = Self::body_form(&parts[1..], clause.span);
            // `(else ...)` is unconditional: it becomes the accumulated tail
            // outright rather than an `if` whose test is the symbol `else`,
            // which would resolve as a variable and be unbound.
            if test.as_symbol().map(|s| &*s == "else").unwrap_or(false) {
                out = body;
                continue;
            }
            // A one-element clause `(test)` yields the TEST's value when truthy,
            // which is the tree-walker's behaviour.
            let consequent = if parts.len() == 1 { test.clone() } else { body };
            out = Spanned::new(
                clause.span,
                SpannedForm::List(vec![
                    Self::sym("if", clause.span),
                    test.clone(),
                    consequent,
                    out,
                ]),
            );
        }
        Ok(out)
    }

    /// `(let* ((a x) (b y)) body...)` => `(let ((a x)) (let ((b y)) body...))`.
    ///
    /// The nesting IS the semantics: each binding sees the ones before it,
    /// which a single flat `let` does not provide.
    fn desugar_let_star(items: &[Spanned], span: Span) -> Result<Spanned, CompileError> {
        if items.len() < 3 {
            return Err(CompileError::bad(
                span,
                "(let* ((name val)...) body...): expected bindings + body",
            ));
        }
        let bindings = items[1]
            .as_list()
            .ok_or_else(|| CompileError::bad(items[1].span, "let*: bindings must be a list"))?;
        // No bindings degenerates to the body — NOT to a `let` with an empty
        // binding list, which `compile_let` rejects.
        if bindings.is_empty() {
            return Ok(Self::body_form(&items[2..], span));
        }
        let mut out = Self::body_form(&items[2..], span);
        for b in bindings.iter().rev() {
            out = Spanned::new(
                b.span,
                SpannedForm::List(vec![
                    Self::sym("let", b.span),
                    Spanned::new(b.span, SpannedForm::List(vec![b.clone()])),
                    out,
                ]),
            );
        }
        Ok(out)
    }

    /// `(letrec ((a x) (b y)) body...)` =>
    /// `(let ((a nil) (b nil)) (set! a x) (set! b y) body...)`.
    ///
    /// The two-phase shape IS the semantics: every name must be BOUND before
    /// any value is evaluated, or mutual recursion cannot see its partner. A
    /// `let*`-style nesting would give `(letrec ((ev ..od..) (od ..ev..)))` an
    /// unbound `od` while evaluating `ev`.
    ///
    /// This works on the VM specifically because closures capture by CELL
    /// (`Arc<Mutex<Value>>`), so a lambda built during phase 1 and assigned in
    /// phase 2 observes the later value through the same cell. A
    /// capture-by-value VM would need a different lowering.
    fn desugar_letrec(items: &[Spanned], span: Span) -> Result<Spanned, CompileError> {
        if items.len() < 3 {
            return Err(CompileError::bad(
                span,
                "(letrec ((name val)...) body...): expected bindings + body",
            ));
        }
        let bindings = items[1]
            .as_list()
            .ok_or_else(|| CompileError::bad(items[1].span, "letrec: bindings must be a list"))?;
        if bindings.is_empty() {
            return Ok(Self::body_form(&items[2..], span));
        }

        let mut nil_binds = Vec::with_capacity(bindings.len());
        let mut assigns = Vec::with_capacity(bindings.len());
        for b in bindings {
            let pair = b.as_list().ok_or_else(|| {
                CompileError::bad(b.span, "letrec: each binding must be (name val)")
            })?;
            if pair.len() != 2 {
                return Err(CompileError::bad(
                    b.span,
                    "letrec: each binding must be (name val)",
                ));
            }
            let name = pair[0].clone();
            nil_binds.push(Spanned::new(
                b.span,
                SpannedForm::List(vec![name.clone(), Spanned::new(b.span, SpannedForm::Nil)]),
            ));
            assigns.push(Spanned::new(
                b.span,
                SpannedForm::List(vec![Self::sym("set!", b.span), name, pair[1].clone()]),
            ));
        }

        let mut body = Vec::with_capacity(assigns.len() + items.len() - 2);
        body.extend(assigns);
        body.extend(items[2..].iter().cloned());

        let mut out = vec![
            Self::sym("let", span),
            Spanned::new(items[1].span, SpannedForm::List(nil_binds)),
        ];
        out.extend(body);
        Ok(Spanned::new(span, SpannedForm::List(out)))
    }

    // ── Special forms ────────────────────────────────────────────

    fn compile_if(
        &mut self,
        items: &[Spanned],
        span: Span,
        tail: bool,
    ) -> Result<(), CompileError> {
        if items.len() < 3 || items.len() > 4 {
            return Err(CompileError::bad(
                span,
                format!("(if c t [e]): expected 2-3 args, got {}", items.len() - 1),
            ));
        }
        self.compile_form(&items[1], false)?;
        let jmp_to_else = self.emit_placeholder(Op::JmpNot(0), items[1].span);
        self.compile_form(&items[2], tail)?;
        let jmp_to_end = self.emit_placeholder(Op::Jmp(0), items[2].span);
        let else_target = self.current().ops.len();
        if items.len() == 4 {
            self.compile_form(&items[3], tail)?;
        } else {
            self.emit_op(Op::Nil, span);
        }
        let end_target = self.current().ops.len();
        self.patch_jmp(jmp_to_else, else_target);
        self.patch_jmp(jmp_to_end, end_target);
        Ok(())
    }

    fn compile_begin(
        &mut self,
        body: &[Spanned],
        span: Span,
        tail: bool,
    ) -> Result<(), CompileError> {
        if body.is_empty() {
            self.emit_op(Op::Nil, span);
            return Ok(());
        }
        let last = body.len() - 1;
        for (i, form) in body.iter().enumerate() {
            self.compile_form(form, tail && i == last)?;
            if i != last {
                self.emit_op(Op::Pop, form.span);
            }
        }
        Ok(())
    }

    fn compile_define(&mut self, items: &[Spanned], span: Span) -> Result<(), CompileError> {
        if items.len() < 3 {
            return Err(CompileError::bad(
                span,
                "(define name expr) | (define (name args) body)",
            ));
        }
        match &items[1].form {
            SpannedForm::Atom(Atom::Symbol(name)) => {
                self.compile_form(&items[2], false)?;
                if self.defines_globally() {
                    let name_idx = self.chunk.names.intern(name.as_str());
                    self.emit_op(Op::StoreGlobal(name_idx), span);
                } else {
                    let slot = self.bind_body_local(name);
                    self.emit_op(Op::StoreLocal(slot), span);
                }
                self.emit_op(Op::Nil, span);
                Ok(())
            }
            SpannedForm::List(head) if !head.is_empty() => {
                let name = head[0].as_symbol().ok_or_else(|| {
                    CompileError::bad(items[1].span, "define: first form-elem must be a symbol")
                })?;
                let slot = (!self.defines_globally()).then(|| self.bind_body_local(name));
                self.compile_lambda_parts(
                    &head[1..],
                    items[1].span,
                    &items[2..],
                    span,
                    Some(Arc::<str>::from(name)),
                )?;
                match slot {
                    Some(slot) => self.emit_op(Op::StoreLocal(slot), span),
                    None => {
                        let name_idx = self.chunk.names.intern(name);
                        self.emit_op(Op::StoreGlobal(name_idx), span);
                    }
                }
                self.emit_op(Op::Nil, span);
                Ok(())
            }
            _ => Err(CompileError::bad(
                items[1].span,
                "define: name must be a symbol or (name args) form",
            )),
        }
    }

    fn compile_let(
        &mut self,
        items: &[Spanned],
        span: Span,
        tail: bool,
    ) -> Result<(), CompileError> {
        if items.len() < 3 {
            return Err(CompileError::bad(
                span,
                "(let ((name val)...) body...): expected at least 1 binding pair + body",
            ));
        }
        let bindings = items[1]
            .as_list()
            .ok_or_else(|| CompileError::bad(items[1].span, "let: bindings must be a list"))?;

        let mut binding_locals: Vec<(Arc<str>, usize)> = Vec::with_capacity(bindings.len());
        for binding in bindings {
            let pair = binding.as_list().ok_or_else(|| {
                CompileError::bad(binding.span, "let: each binding must be (name val)")
            })?;
            if pair.len() != 2 {
                return Err(CompileError::bad(
                    binding.span,
                    "let: each binding must be exactly (name val)",
                ));
            }
            let name = pair[0].as_symbol().ok_or_else(|| {
                CompileError::bad(pair[0].span, "let: binding name must be a symbol")
            })?;
            self.compile_form(&pair[1], false)?;
            let local_idx = self.alloc_local();
            binding_locals.push((Arc::<str>::from(name), local_idx));
        }
        for (_, local_idx) in binding_locals.iter().rev() {
            self.emit_op(Op::StoreLocal(*local_idx), span);
        }
        self.push_scope();
        for (name, idx) in &binding_locals {
            self.scope_define(name.clone(), *idx);
        }

        let body = &items[2..];
        self.reserve_body_defines(body);
        let last = body.len().saturating_sub(1);
        for (i, form) in body.iter().enumerate() {
            self.compile_form(form, tail && i == last)?;
            if i != last {
                self.emit_op(Op::Pop, form.span);
            }
        }
        if body.is_empty() {
            self.emit_op(Op::Nil, span);
        }
        self.pop_scope();
        Ok(())
    }

    fn compile_lambda(&mut self, items: &[Spanned], span: Span) -> Result<(), CompileError> {
        self.compile_lambda_named(items, span, None)
    }

    fn compile_lambda_named(
        &mut self,
        items: &[Spanned],
        span: Span,
        name: Option<Arc<str>>,
    ) -> Result<(), CompileError> {
        if items.len() < 3 {
            return Err(CompileError::bad(
                span,
                "(lambda (params) body...): expected param list + body",
            ));
        }
        let param_list: &[Spanned] = match &items[1].form {
            SpannedForm::Nil => &[],
            SpannedForm::List(xs) => xs,
            _ => {
                return Err(CompileError::bad(
                    items[1].span,
                    "lambda: params must be a list",
                ));
            }
        };
        self.compile_lambda_parts(param_list, items[1].span, &items[2..], span, name)
    }

    /// Compile a lambda from its parameter list and body, borrowed where they
    /// stand: `(lambda params body...)` and `(define (name params...) body...)`
    /// both reach here, and neither copies its body to build the other's shape.
    fn compile_lambda_parts(
        &mut self,
        param_list: &[Spanned],
        params_span: Span,
        body_forms: &[Spanned],
        span: Span,
        name: Option<Arc<str>>,
    ) -> Result<(), CompileError> {
        let mut params: Vec<Arc<str>> = Vec::new();
        let mut rest: Option<Arc<str>> = None;
        let mut i = 0;
        while i < param_list.len() {
            let s = param_list[i].as_symbol().ok_or_else(|| {
                CompileError::bad(param_list[i].span, "lambda: param must be a symbol")
            })?;
            if s == "&rest" {
                let name = param_list
                    .get(i + 1)
                    .and_then(Spanned::as_symbol)
                    .ok_or_else(|| CompileError::bad(params_span, "lambda: &rest needs a name"))?;
                rest = Some(Arc::<str>::from(name));
                if i + 2 != param_list.len() {
                    return Err(CompileError::bad(
                        params_span,
                        "lambda: &rest must be the last param",
                    ));
                }
                break;
            }
            params.push(Arc::<str>::from(s));
            i += 1;
        }

        // Push a fresh FnCompiler for the lambda body. Any captures
        // it discovers will record into THIS new FnCompiler — and
        // also into intermediate FnCompilers if the chain is nested.
        let initial_locals = params.len() + usize::from(rest.is_some());
        let mut sub = FnCompiler::new();
        sub.locals_count = initial_locals;
        sub.params_count = initial_locals;
        sub.next_local = initial_locals;
        for (i, name) in params.iter().enumerate() {
            sub.scopes[0].bindings.push((name.clone(), i));
        }
        if let Some(name) = &rest {
            sub.scopes[0].bindings.push((name.clone(), params.len()));
        }
        self.fn_stack.push(sub);

        self.reserve_body_defines(body_forms);
        let last = body_forms.len() - 1;
        for (i, form) in body_forms.iter().enumerate() {
            self.compile_form(form, /*tail=*/ i == last)?;
            if i != last {
                self.emit_op(Op::Pop, form.span);
            }
        }
        self.emit_op(Op::Return, span);

        // Pop the fn compiler and store as a CompiledFn in fn_table.
        let sub = self.fn_stack.pop().expect("just pushed");
        let compiled = CompiledFn {
            params,
            rest,
            locals: sub.locals_count,
            captures: sub.captures,
            ops: sub.ops,
            spans: sub.spans,
            source_span: span,
            // Preserve the lambda's source body so apply() can lift
            // a Foreign(CompiledClosure) back to a tree-walker
            // Closure when it flows into a native HoF.
            source_body: body_forms.to_vec(),
            name,
            fused: std::sync::OnceLock::new(),
        };
        let fn_idx = self.chunk.fn_table.len();
        self.chunk.fn_table.push(Arc::new(compiled));
        self.emit_op(Op::MakeClosure(fn_idx), span);
        Ok(())
    }

    fn compile_set(&mut self, items: &[Spanned], span: Span) -> Result<(), CompileError> {
        if items.len() != 3 {
            return Err(CompileError::bad(span, "(set! name expr): expected 2 args"));
        }
        let name = items[1]
            .as_symbol()
            .ok_or_else(|| CompileError::bad(items[1].span, "set!: first arg must be a symbol"))?;
        self.compile_form(&items[2], false)?;
        self.emit_store_name(name, span);
        self.emit_op(Op::Nil, span);
        Ok(())
    }

    fn compile_and(
        &mut self,
        exprs: &[Spanned],
        span: Span,
        tail: bool,
    ) -> Result<(), CompileError> {
        if exprs.is_empty() {
            self.emit_op(Op::True, span);
            return Ok(());
        }
        let mut end_jumps: Vec<usize> = Vec::new();
        let last = exprs.len() - 1;
        for (i, e) in exprs.iter().enumerate() {
            self.compile_form(e, tail && i == last)?;
            if i != last {
                self.emit_op(Op::Dup, e.span);
                let j = self.emit_placeholder(Op::JmpNot(0), e.span);
                end_jumps.push(j);
                self.emit_op(Op::Pop, e.span);
            }
        }
        let end = self.current().ops.len();
        for j in end_jumps {
            self.patch_jmp(j, end);
        }
        Ok(())
    }

    fn compile_or(
        &mut self,
        exprs: &[Spanned],
        span: Span,
        tail: bool,
    ) -> Result<(), CompileError> {
        if exprs.is_empty() {
            self.emit_op(Op::False, span);
            return Ok(());
        }
        let mut end_jumps: Vec<usize> = Vec::new();
        let last = exprs.len() - 1;
        for (i, e) in exprs.iter().enumerate() {
            self.compile_form(e, tail && i == last)?;
            if i != last {
                self.emit_op(Op::Dup, e.span);
                let j = self.emit_placeholder(Op::JmpIf(0), e.span);
                end_jumps.push(j);
                self.emit_op(Op::Pop, e.span);
            }
        }
        let end = self.current().ops.len();
        for j in end_jumps {
            self.patch_jmp(j, end);
        }
        Ok(())
    }

    /// Compile `(try body... (catch (e) handler...))` to:
    ///
    /// ```text
    ///   PushHandler catch_ip, e_local
    ///   ... body in order, last value left on stack ...
    ///   PopHandler
    ///   Jmp end
    /// catch_ip:
    ///   ... handler body, with `e` bound to the error value
    ///   stored in e_local before this label runs ...
    /// end:
    /// ```
    ///
    /// If body succeeds: value on stack, handler popped, jump over
    /// the catch. If body raises: VM unwinds to this frame, binds
    /// the error to e_local, jumps to catch_ip; handler body runs
    /// with `e` resolvable as a local.
    fn compile_try(
        &mut self,
        items: &[Spanned],
        span: Span,
        tail: bool,
    ) -> Result<(), CompileError> {
        if items.len() < 3 {
            return Err(CompileError::bad(
                span,
                "(try body... (catch (e) handler...)): need body + catch",
            ));
        }
        // Last form must be a (catch ...) clause.
        let catch_form = items.last().unwrap();
        let catch_list = catch_form.as_list().ok_or_else(|| {
            CompileError::bad(
                catch_form.span,
                "try: last form must be a (catch ...) clause",
            )
        })?;
        if catch_list.is_empty() || catch_list[0].as_symbol() != Some("catch") {
            return Err(CompileError::bad(
                catch_form.span,
                "try: last form must be (catch (binding) handler...)",
            ));
        }
        if catch_list.len() < 3 {
            return Err(CompileError::bad(
                catch_form.span,
                "(catch (binding) handler...): need binding + at least one handler form",
            ));
        }
        let binding_list = catch_list[1].as_list().ok_or_else(|| {
            CompileError::bad(
                catch_list[1].span,
                "catch: binding must be a 1-element list (e)",
            )
        })?;
        if binding_list.len() != 1 {
            return Err(CompileError::bad(
                catch_list[1].span,
                "catch: binding must bind exactly one symbol",
            ));
        }
        let error_name = binding_list[0].as_symbol().ok_or_else(|| {
            CompileError::bad(binding_list[0].span, "catch: binding must be a symbol")
        })?;

        // Allocate a local slot for the error binding. Reserve it
        // BEFORE pushing handler so the slot exists when the runtime
        // writes into it.
        let error_local = self.alloc_local();

        let push_handler_ip = self.emit_placeholder(
            Op::PushHandler {
                catch_ip: 0,
                error_local,
            },
            span,
        );

        // Body: every form except the trailing catch.
        let body = &items[1..items.len() - 1];
        if body.is_empty() {
            // No body forms — push nil so the success branch has a
            // value on the stack.
            self.emit_op(Op::Nil, span);
        } else {
            let last = body.len() - 1;
            for (i, form) in body.iter().enumerate() {
                self.compile_form(form, /*tail=*/ false)?;
                if i != last {
                    self.emit_op(Op::Pop, form.span);
                }
            }
        }

        // Body succeeded — pop the handler and skip over the catch.
        self.emit_op(Op::PopHandler, span);
        let jmp_to_end = self.emit_placeholder(Op::Jmp(0), span);

        // Catch target. The runtime jumped here on error and has
        // already stored the error Value in `error_local`. We need
        // to bring `error_name` into a lexical scope for the handler
        // body. Push a fresh scope so the binding doesn't leak.
        let catch_target_ip = self.current().ops.len();
        self.push_scope();
        self.scope_define(Arc::<str>::from(error_name), error_local);

        let handler_body = &catch_list[2..];
        let last = handler_body.len() - 1;
        for (i, form) in handler_body.iter().enumerate() {
            self.compile_form(form, tail && i == last)?;
            if i != last {
                self.emit_op(Op::Pop, form.span);
            }
        }
        self.pop_scope();

        let end_ip = self.current().ops.len();

        // Patch the jumps with their final targets.
        self.patch_push_handler(push_handler_ip, catch_target_ip);
        self.patch_jmp(jmp_to_end, end_ip);
        Ok(())
    }

    fn patch_push_handler(&mut self, ip: usize, target: usize) {
        let f = self.current_mut();
        let op = match &f.ops[ip] {
            Op::PushHandler { error_local, .. } => Op::PushHandler {
                catch_ip: target,
                error_local: *error_local,
            },
            other => panic!("patch_push_handler on non-PushHandler: {other:?}"),
        };
        f.ops[ip] = op;
    }

    fn compile_not(&mut self, items: &[Spanned], span: Span) -> Result<(), CompileError> {
        if items.len() != 2 {
            return Err(CompileError::bad(span, "(not x): expected 1 arg"));
        }
        self.compile_form(&items[1], false)?;
        let jmp_to_false = self.emit_placeholder(Op::JmpNot(0), span);
        self.emit_op(Op::False, span);
        let jmp_to_end = self.emit_placeholder(Op::Jmp(0), span);
        let true_target = self.current().ops.len();
        self.patch_jmp(jmp_to_false, true_target);
        self.emit_op(Op::True, span);
        let end = self.current().ops.len();
        self.patch_jmp(jmp_to_end, end);
        Ok(())
    }

    fn compile_call(
        &mut self,
        items: &[Spanned],
        span: Span,
        tail: bool,
    ) -> Result<(), CompileError> {
        self.compile_form(&items[0], false)?;
        let operator = self.global_operator(items);
        for arg in &items[1..] {
            self.compile_form(arg, false)?;
        }
        let arity = items.len() - 1;
        if let Some(kind) = operator {
            self.emit_op(Op::Arith(kind), span);
        } else if tail {
            self.emit_op(Op::TailCall(arity), span);
        } else {
            self.emit_op(Op::Call(arity), span);
        }
        Ok(())
    }

    // ── Helpers ──────────────────────────────────────────────────

    fn global_operator(&self, items: &[Spanned]) -> Option<Arith> {
        if items.len() != 3 || !matches!(&items[0].form, SpannedForm::Atom(Atom::Symbol(_))) {
            return None;
        }
        match self.current().ops.last() {
            Some(Op::LoadGlobal(idx)) => Arith::of(self.chunk.names.get(*idx)),
            _ => None,
        }
    }

    fn emit_op(&mut self, op: Op, span: Span) {
        let f = self.current_mut();
        f.ops.push(op);
        f.spans.push(span);
    }

    fn emit_const(&mut self, v: Value, span: Span) {
        let idx = self.chunk.consts.push(v);
        self.emit_op(Op::Const(idx), span);
    }

    fn emit_placeholder(&mut self, op: Op, span: Span) -> usize {
        let ip = self.current().ops.len();
        self.emit_op(op, span);
        ip
    }

    fn patch_jmp(&mut self, ip: usize, target: usize) {
        let f = self.current_mut();
        let op = match &f.ops[ip] {
            Op::Jmp(_) => Op::Jmp(target),
            Op::JmpNot(_) => Op::JmpNot(target),
            Op::JmpIf(_) => Op::JmpIf(target),
            other => panic!("patch_jmp on non-jmp op: {other:?}"),
        };
        f.ops[ip] = op;
    }

    fn alloc_local(&mut self) -> usize {
        let f = self.current_mut();
        let idx = f.next_local;
        f.next_local += 1;
        f.locals_count = f.locals_count.max(f.next_local);
        idx
    }

    fn push_scope(&mut self) {
        self.current_mut().scopes.push(Scope::default());
    }

    fn pop_scope(&mut self) {
        self.current_mut().scopes.pop();
    }

    fn defines_globally(&self) -> bool {
        self.fn_stack.len() == 1 && self.current().scopes.len() == 1
    }

    fn bind_body_local(&mut self, name: &str) -> usize {
        let scope = self.current().scopes.last().expect("at least one scope");
        if let Some((_, idx)) = scope.bindings.iter().rev().find(|(n, _)| &**n == name) {
            return *idx;
        }
        let reserved = scope.pending.iter().position(|(n, _)| &**n == name);
        let (name, idx) = match reserved {
            Some(pos) => self
                .current_mut()
                .scopes
                .last_mut()
                .expect("at least one scope")
                .pending
                .remove(pos),
            None => (Arc::<str>::from(name), self.alloc_local()),
        };
        self.scope_define(name, idx);
        idx
    }

    fn reserve_body_defines(&mut self, body: &[Spanned]) {
        if self.defines_globally() {
            return;
        }
        let mut names = Vec::new();
        collect_body_defines(body, &mut names);
        for name in names {
            let scope = self.current().scopes.last().expect("at least one scope");
            let known = scope
                .bindings
                .iter()
                .chain(scope.pending.iter())
                .any(|(n, _)| &**n == name);
            if known {
                continue;
            }
            let idx = self.alloc_local();
            self.current_mut()
                .scopes
                .last_mut()
                .expect("at least one scope")
                .pending
                .push((Arc::<str>::from(name), idx));
        }
    }

    fn scope_define(&mut self, name: Arc<str>, idx: usize) {
        self.current_mut()
            .scopes
            .last_mut()
            .expect("at least one scope")
            .bindings
            .push((name, idx));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tatara_lisp::read_spanned;

    fn compile_str(src: &str) -> Chunk {
        let forms = read_spanned(src).unwrap();
        compile_program(&forms).unwrap()
    }

    #[test]
    fn compile_int_literal() {
        let c = compile_str("42");
        assert!(matches!(c.top.ops[0], Op::Int(42)));
        assert!(matches!(c.top.ops[1], Op::Halt));
    }

    #[test]
    fn compile_arithmetic_call() {
        let c = compile_str("(+ 1 2)");
        assert!(matches!(c.top.ops[0], Op::LoadGlobal(_)));
        assert!(matches!(c.top.ops[1], Op::Int(1)));
        assert!(matches!(c.top.ops[2], Op::Int(2)));
        assert!(matches!(c.top.ops[3], Op::Arith(Arith::Add)));
    }

    #[test]
    fn an_operator_reached_any_other_way_is_a_call() {
        let local = compile_str("((lambda (+) (+ 1 2)) -)");
        assert!(local.fn_table[0]
            .ops
            .iter()
            .all(|op| !matches!(op, Op::Arith(_))));
        let computed = compile_str("((if #t + -) 1 2)");
        assert!(computed
            .top
            .ops
            .iter()
            .all(|op| !matches!(op, Op::Arith(_))));
        let three = compile_str("(+ 1 2 3)");
        assert!(three.top.ops.iter().all(|op| !matches!(op, Op::Arith(_))));
    }

    #[test]
    fn compile_if_emits_jumps() {
        let c = compile_str("(if #t 1 2)");
        let has_jmp_not = c.top.ops.iter().any(|o| matches!(o, Op::JmpNot(_)));
        let has_jmp = c.top.ops.iter().any(|o| matches!(o, Op::Jmp(_)));
        assert!(has_jmp_not && has_jmp);
    }

    #[test]
    fn compile_let_uses_locals() {
        let c = compile_str("(let ((x 10) (y 20)) (+ x y))");
        let has_store_local = c.top.ops.iter().any(|o| matches!(o, Op::StoreLocal(_)));
        let has_load_local = c.top.ops.iter().any(|o| matches!(o, Op::LoadLocal(_)));
        assert!(has_store_local && has_load_local);
    }

    #[test]
    fn compile_define_lambda_registers_fn() {
        let c = compile_str("(define (sq x) (* x x))");
        assert_eq!(c.fn_table.len(), 1);
        assert_eq!(c.fn_table[0].params.len(), 1);
    }

    #[test]
    fn compile_lambda_emits_make_closure() {
        let c = compile_str("(lambda (x) x)");
        let has_make = c.top.ops.iter().any(|o| matches!(o, Op::MakeClosure(0)));
        assert!(has_make);
    }

    #[test]
    fn compile_quote_yields_const() {
        let c = compile_str("'foo");
        assert!(matches!(c.top.ops[0], Op::Const(_)));
    }

    #[test]
    fn compile_lambda_captures_outer_let_local() {
        // (let ((x 10)) (lambda (y) (+ x y))) — the lambda's body
        // emits LoadCaptured for x (outer-let local) and LoadLocal
        // for y (own param). The lambda's CompiledFn must record
        // x in `captures` with source = Local(parent's x slot).
        let c = compile_str("(let ((x 10)) (lambda (y) (+ x y)))");
        assert_eq!(c.fn_table.len(), 1);
        let fn_def = &c.fn_table[0];
        assert_eq!(fn_def.captures.len(), 1);
        assert_eq!(&*fn_def.captures[0].0, "x");
        assert!(matches!(fn_def.captures[0].1, CaptureSource::Local(_)));
        let has_load_captured = fn_def.ops.iter().any(|o| matches!(o, Op::LoadCaptured(_)));
        assert!(has_load_captured);
    }

    #[test]
    fn compile_nested_lambdas_chain_captures() {
        // (let ((x 5))
        //   (lambda (a) (lambda (b) (+ x a b))))
        // Inner lambda captures x (chained — from the outer lambda's
        // captures, not directly from the let) AND a (from the outer
        // lambda's locals). Outer lambda captures x from the let.
        // fn_table order is registration-order: inner is compiled
        // first (during outer's body compilation) and gets index 0;
        // outer gets index 1.
        let c = compile_str("(let ((x 5)) (lambda (a) (lambda (b) (+ x a b))))");
        assert_eq!(c.fn_table.len(), 2);
        // Inner lambda — captures both x and a.
        let inner = &c.fn_table[0];
        let names: Vec<&str> = inner.captures.iter().map(|(n, _)| &**n).collect();
        assert!(names.contains(&"x"));
        assert!(names.contains(&"a"));
        // x in inner should be Captured(_) — chained via outer's captures.
        let x_src = inner.captures.iter().find(|(n, _)| &**n == "x").unwrap().1;
        assert!(matches!(x_src, CaptureSource::Captured(_)));
        // a in inner should be Local(_) — outer's a is its own param.
        let a_src = inner.captures.iter().find(|(n, _)| &**n == "a").unwrap().1;
        assert!(matches!(a_src, CaptureSource::Local(_)));
        // Outer lambda — captures only x (a is its own param).
        let outer = &c.fn_table[1];
        assert_eq!(outer.captures.len(), 1);
        assert_eq!(&*outer.captures[0].0, "x");
        assert!(matches!(outer.captures[0].1, CaptureSource::Local(_)));
    }

    // ---- VM special-form coverage gate -------------------------------
    //
    // These replace a size-floor assertion that structurally could not see
    // a missing form. Six forms (quasiquote, cond, when, unless, let*,
    // letrec) were reaching the wildcard and miscompiling into calls to
    // unbound globals when these were written.

    /// **The real coverage gate: no recognized special form may compile to
    /// a `LoadGlobal` of its own head symbol.**
    ///
    /// This inspects EMITTED BYTECODE rather than comparing a declaration
    /// against a predicate derived from it — an earlier version of this test
    /// did the latter and was vacuous: `is_vm_fallback` is computed FROM
    /// `vm_disposition`, so asserting they agree proves nothing. Verified by
    /// deliberately mis-declaring `cond` as `Compiled`; the tautological
    /// version stayed green, this version goes red.
    ///
    /// A form that reaches `_ => compile_call` emits
    /// `LoadGlobal(<its own name>)`, which is the silent miscompile: a
    /// runtime `Unbound` raised only if the branch executes.
    #[test]
    fn no_special_form_compiles_to_a_global_load_of_itself() {
        use crate::special::SpecialForm;

        // A minimal, well-formed program per form. Each must lower to
        // something other than a call to a global named after the form.
        let sources: &[(&str, &str)] = &[
            ("quote", "(quote a)"),
            ("quasiquote", "(quasiquote (a b))"),
            ("if", "(if #t 1 2)"),
            ("cond", "(cond (#t 1))"),
            ("when", "(when #t 1)"),
            ("unless", "(unless #f 1)"),
            ("let", "(let ((x 1)) x)"),
            ("let*", "(let* ((x 1)) x)"),
            ("letrec", "(letrec ((f (lambda () 1))) (f))"),
            ("lambda", "(lambda (x) x)"),
            ("define", "(define x 1)"),
            ("set!", "(begin (define x 1) (set! x 2))"),
            ("begin", "(begin 1 2)"),
            ("and", "(and #t #f)"),
            ("or", "(or #t #f)"),
            ("not", "(not #f)"),
            ("try", "(try 1 (catch (e) 2))"),
            ("macroexpand-1", "(macroexpand-1 (quote (f)))"),
            ("macroexpand", "(macroexpand (quote (f)))"),
            ("delay", "(delay 1)"),
            ("eval", "(eval (quote 1))"),
            ("provide", "(provide a)"),
            ("require", "(require \"m\")"),
        ];

        // Every declared form has a probe — otherwise a new form could be
        // added and silently skipped by this gate.
        for form in SpecialForm::ALL {
            assert!(
                sources.iter().any(|(n, _)| *n == form.symbol()),
                "no probe source for special form {:?} ({}) — add one, or \
                 this gate cannot see it",
                form,
                form.symbol()
            );
        }

        let mut miscompiled = Vec::new();
        for (name, src) in sources {
            let forms = match tatara_lisp::read_spanned(src) {
                Ok(f) => f,
                Err(e) => panic!("probe for {name:?} did not parse: {e:?}"),
            };
            let chunk = match compile_program(&forms) {
                Ok(c) => c,
                // A compile error is a LOUD failure, which is acceptable —
                // the bug this gate exists to catch is the SILENT one.
                Err(_) => continue,
            };
            if chunk_loads_global(&chunk, name) {
                miscompiled.push(*name);
            }
        }

        assert!(
            miscompiled.is_empty(),
            "special forms that compiled to a LoadGlobal of their own head \
             symbol — they fell through the wildcard in compile_list and \
             will raise a runtime Unbound only if the branch executes: {miscompiled:?}"
        );
    }

    /// Does any function in the chunk load a global by this name?
    fn chunk_loads_global(chunk: &Chunk, name: &str) -> bool {
        let needle = chunk.names.names.iter().position(|n| &**n == name);
        let Some(idx) = needle else {
            return false;
        };
        let hits = |ops: &[Op]| {
            ops.iter()
                .any(|op| matches!(op, Op::LoadGlobal(i) if *i == idx))
        };
        hits(&chunk.top.ops) || chunk.fn_table.iter().any(|f| hits(&f.ops))
    }

    /// `SpecialForm::ALL` is complete: every symbol `from_symbol` accepts
    /// round-trips through `ALL`. Guards against adding a variant and
    /// forgetting the table the coverage gate walks.
    #[test]
    fn all_covers_every_from_symbol_name() {
        use crate::special::SpecialForm;

        for form in SpecialForm::ALL {
            let name = form.symbol();
            assert_eq!(
                SpecialForm::from_symbol(name),
                Some(*form),
                "SpecialForm::{form:?}.symbol() = {name:?} does not round-trip"
            );
        }
    }

    /// The retained documentation list has not drifted from the derived set.
    #[test]
    fn documented_fallback_list_is_a_subset_of_the_derived_set() {
        for name in VM_FALLBACK_FORMS {
            assert!(
                is_vm_fallback(name),
                "{name:?} is in VM_FALLBACK_FORMS but no longer derives as a \
                 fallback — the comment and the code have drifted"
            );
        }
    }

    /// Anti-vacuity: the gate can actually fail. A symbol that is not a
    /// special form must NOT be treated as a fallback, or the coverage test
    /// above would pass trivially by routing everything to the tree-walker.
    #[test]
    fn fallback_predicate_rejects_non_special_forms() {
        assert!(!is_vm_fallback("map"));
        assert!(!is_vm_fallback("some-user-function"));
        assert!(!is_vm_fallback(""));
    }
}
