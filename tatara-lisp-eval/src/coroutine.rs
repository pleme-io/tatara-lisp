//! Coroutines: a function that can stop in the middle, hand a value out, and
//! go on later with the value it is given.
//!
//! A coroutine is one more [`Vm`] whose stack is kept between two calls, so it
//! stops at any depth of calls the VM runs. It cannot stop inside a function
//! that a built-in calls, such as the one given to `map`, or inside a function
//! that holds `eval`, `delay` or `macroexpand`: that is refused by name. Any
//! other function the tree-walker made runs on the VM inside a coroutine, in
//! the environment it was made in.
//!
//! | word | what it does |
//! |---|---|
//! | `(coroutine f)` | a coroutine that has not started; `f` takes the first value sent, or nothing |
//! | `(coroutine-resume c v)` | run `c` until it hands a value over or ends, and answer that value |
//! | `(coroutine-yield v)` | hand `v` to whoever resumed, and answer what the next resume sends |
//! | `(coroutine-done? c)` | whether `c` has ended, by its last value or by an error |
//! | `(coroutine? v)` | whether `v` is a coroutine |
//!
//! An error a coroutine does not catch leaves through `coroutine-resume` and
//! ends it. A coroutine that is dropped before its end runs no more of its
//! code, so its `finally` parts do not run.
//!
//! ```
//! use tatara_lisp_eval::{install_full_stdlib_with, read_spanned, Interpreter, Value};
//! let mut i: Interpreter<()> = Interpreter::new();
//! install_full_stdlib_with(&mut i, &mut ());
//! let src = "(define c (coroutine (lambda (a) (+ a (coroutine-yield (* a 2))))))
//!            (list (coroutine-resume c 5) (coroutine-resume c 7) (coroutine-done? c))";
//! let out = i.eval_program_vm(&read_spanned(src).unwrap(), &mut ()).unwrap();
//! assert_eq!(out.to_string(), "(10 12 #t)");
//! ```

use std::sync::{Arc, Mutex};

use tatara_lisp::Span;

use crate::error::{EvalError, Result};
use crate::eval::Interpreter;
use crate::ffi::{Arity, Caller};
use crate::value::Value;
use crate::vm::run::{compiled, hand_over, CompiledClosure, Turn};
use crate::vm::Vm;

pub const YIELD: &str = "coroutine-yield";

const MAKE: &str = "coroutine";

const RESUME: &str = "coroutine-resume";

/// Names registered by [`install_coroutines`].
pub const COROUTINE_NAMES: &[&str] = &[MAKE, "coroutine-done?", RESUME, YIELD, "coroutine?"];

enum State {
    Waiting(Arc<CompiledClosure>, Box<Vm>),
    Running,
    Ended,
}

struct Coroutine(Mutex<State>);

impl Coroutine {
    fn set(&self, state: State) -> State {
        let mut held = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::replace(&mut *held, state)
    }

    fn ended(&self) -> bool {
        let held = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        matches!(*held, State::Ended)
    }
}

fn expected(v: &Value, at: Span) -> Result<Arc<Coroutine>> {
    match v {
        Value::Foreign(any) => Arc::clone(any)
            .downcast::<Coroutine>()
            .map_err(|_| EvalError::type_mismatch(MAKE, v.type_name(), at)),
        other => Err(EvalError::type_mismatch(MAKE, other.type_name(), at)),
    }
}

fn function(v: &Value, at: Span) -> Result<Arc<CompiledClosure>> {
    let refused = |why: &str| EvalError::native_fn(MAKE, why, at);
    match v {
        Value::Foreign(any) => Arc::clone(any)
            .downcast::<CompiledClosure>()
            .map_err(|_| refused("takes a function")),
        Value::Closure(c) => compiled(c).map(Arc::new).ok_or_else(|| {
            refused(
                "takes a function the VM can run, and this one holds a form only the tree-walker runs",
            )
        }),
        Value::NativeFn(_) => Err(refused(
            "takes a function written in the language, not a built-in",
        )),
        _ => Err(refused("takes a function")),
    }
}

fn resume<H: 'static>(
    c: &Coroutine,
    sent: Value,
    at: Span,
    caller: &Caller<H>,
    host: &mut H,
) -> Result<Value> {
    let (f, mut vm) = match c.set(State::Running) {
        State::Waiting(f, vm) => (f, vm),
        State::Running => {
            return Err(EvalError::native_fn(
                RESUME,
                "the coroutine runs already",
                at,
            ));
        }
        State::Ended => {
            c.set(State::Ended);
            return Err(EvalError::native_fn(RESUME, "the coroutine has ended", at));
        }
    };
    match vm.turn(&f, sent, at, caller.registry, caller.expander, host) {
        Ok(Turn::Handed(v)) => {
            c.set(State::Waiting(f, vm));
            Ok(v)
        }
        Ok(Turn::Ended(v)) => {
            c.set(State::Ended);
            Ok(v)
        }
        Err(e) => {
            c.set(State::Ended);
            Err(e)
        }
    }
}

pub fn install_coroutines<H: 'static>(interp: &mut Interpreter<H>) {
    interp.register_fn(MAKE, Arity::Exact(1), |args: &[Value], _: &mut H, at| {
        let f = function(&args[0], at)?;
        Ok(Value::Foreign(Arc::new(Coroutine(Mutex::new(
            State::Waiting(f, Box::new(Vm::for_coroutine())),
        )))))
    });
    interp.register_fn(YIELD, Arity::Exact(1), |args: &[Value], _: &mut H, _| {
        Ok(hand_over(args[0].clone()))
    });
    interp.register_fn(
        "coroutine-done?",
        Arity::Exact(1),
        |args: &[Value], _: &mut H, at| Ok(Value::Bool(expected(&args[0], at)?.ended())),
    );
    interp.register_fn(
        "coroutine?",
        Arity::Exact(1),
        |args: &[Value], _: &mut H, at| Ok(Value::Bool(expected(&args[0], at).is_ok())),
    );
    interp.register_higher_order_fn(
        RESUME,
        Arity::Exact(2),
        |args: &[Value], host: &mut H, caller: &Caller<H>, at: Span| {
            let c = expected(&args[0], at)?;
            resume(&c, args[1].clone(), at, caller, host)
        },
    );
}
