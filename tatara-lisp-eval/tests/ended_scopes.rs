use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tatara_lisp_eval::{
    install_full_stdlib_with, read_spanned, Arity, EvalError, Interpreter, Span, Value, ValueCell,
};

const CALLS: usize = 2000;

struct Sentinel(Arc<AtomicUsize>);

impl Drop for Sentinel {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

struct Opaque(#[allow(dead_code)] Value);

#[derive(Clone, Copy, Debug)]
enum On {
    Walker,
    Vm,
}

const BOTH: [On; 2] = [On::Walker, On::Vm];

struct Program {
    interp: Interpreter<()>,
    freed: Arc<AtomicUsize>,
    on: On,
}

fn cell_of(v: &Value, span: Span) -> Result<&ValueCell, EvalError> {
    match v {
        Value::Foreign(any) => any
            .downcast_ref::<ValueCell>()
            .ok_or_else(|| EvalError::type_mismatch("cell", v.type_name(), span)),
        _ => Err(EvalError::type_mismatch("cell", v.type_name(), span)),
    }
}

fn install(interp: &mut Interpreter<()>, freed: &Arc<AtomicUsize>) {
    let counter = freed.clone();
    interp.register_fn(
        "sentinel",
        Arity::Exact(0),
        move |_: &[Value], _: &mut (), _: Span| {
            Ok(Value::Foreign(Arc::new(Sentinel(counter.clone()))))
        },
    );
    interp.register_fn(
        "cell",
        Arity::Exact(1),
        |a: &[Value], _: &mut (), _: Span| {
            Ok(Value::Foreign(Arc::new(ValueCell::new(a[0].clone()))))
        },
    );
    interp.register_fn(
        "cell-get",
        Arity::Exact(1),
        |a: &[Value], _: &mut (), sp: Span| Ok(cell_of(&a[0], sp)?.get()),
    );
    interp.register_fn(
        "cell-put",
        Arity::Exact(2),
        |a: &[Value], _: &mut (), sp: Span| {
            cell_of(&a[0], sp)?.put(a[1].clone());
            Ok(Value::Nil)
        },
    );
    interp.register_fn(
        "opaque",
        Arity::Exact(1),
        |a: &[Value], _: &mut (), _: Span| Ok(Value::Foreign(Arc::new(Opaque(a[0].clone())))),
    );
}

impl Program {
    fn new(on: On) -> Self {
        let mut interp = Interpreter::new();
        install_full_stdlib_with(&mut interp, &mut ());
        let freed = Arc::new(AtomicUsize::new(0));
        install(&mut interp, &freed);
        Self { interp, freed, on }
    }

    fn fork(&self) -> Self {
        Self {
            interp: self.interp.fork(),
            freed: self.freed.clone(),
            on: self.on,
        }
    }

    fn try_run(&mut self, src: &str) -> Result<Value, String> {
        let forms = read_spanned(src).expect("reads");
        match self.on {
            On::Walker => self
                .interp
                .eval_program(&forms, &mut ())
                .map_err(|e| e.to_string()),
            On::Vm => self
                .interp
                .eval_program_vm(&forms, &mut ())
                .map_err(|e| e.to_string()),
        }
    }

    fn run(&mut self, src: &str) -> String {
        match self.try_run(src) {
            Ok(v) => format!("{v}"),
            Err(e) => panic!("{:?}: {src}\n  failed: {e}", self.on),
        }
    }

    fn freed(&self) -> usize {
        self.freed.load(Ordering::SeqCst)
    }
}

const HELPERS: &str = "(define (each-of xs f) (map f xs)) \
                       (define (hand-on xs f) (each-of xs (lambda (x) (f x))))";

const SHAPES: &[(&str, &str)] = &[
    (
        "a lambda handed to the last call, beside a local function",
        "(define (step) (define s (sentinel)) (define own (lambda (x) (+ x 1))) \
           (each-of (list 1 2) (lambda (x) (own x))))",
    ),
    (
        "the same through two last calls",
        "(define (step) (define s (sentinel)) (define own (lambda (x) (+ x 1))) \
           (hand-on (list 1 2) (lambda (x) (own x))))",
    ),
    (
        "the same through apply",
        "(define (step) (define s (sentinel)) (define own (lambda (x) (+ x 1))) \
           (apply (lambda (xs f) (each-of xs f)) (list (list 1 2) (lambda (x) (own x)))))",
    ),
    (
        "a map of functions",
        "(define (step) (define s (sentinel)) (define m (hash-map :go (lambda (x) (+ x 1)))) \
           ((hash-map-get m :go) 1))",
    ),
    (
        "one function twice in a map, and by its own name",
        "(define (step) (define s (sentinel)) (define own (lambda (x) (+ x 1))) \
           (define m (hash-map :go own :to own)) ((hash-map-get m :go) 1))",
    ),
    (
        "a map in a list in a map",
        "(define (step) (define s (sentinel)) \
           (define m (hash-map :in (list (hash-map :go (lambda (x) (+ x 1)))))) \
           ((hash-map-get (car (hash-map-get m :in)) :go) 1))",
    ),
    (
        "a list of functions",
        "(define (step) (define s (sentinel)) (define fs (list (lambda (x) (+ x 1)))) \
           ((car fs) 1))",
    ),
    (
        "a cell with a function",
        "(define (step) (define s (sentinel)) (define c (cell (lambda (x) (+ x 1)))) \
           ((cell-get c) 1))",
    ),
    (
        "a function that calls itself through its cell, as the last call",
        "(define (step) (define s (sentinel)) (define c (cell 0)) \
           (cell-put c (lambda (n) (if (= n 0) 0 ((cell-get c) (- n 1))))) \
           ((cell-get c) 3))",
    ),
    (
        "two functions that call each other",
        "(define (step) (define s (sentinel)) \
           (define ev (lambda (n) (if (= n 0) 1 (od (- n 1))))) \
           (define od (lambda (n) (if (= n 0) 0 (ev (- n 1))))) \
           (ev 4))",
    ),
    (
        "partial, compose and memoize over a local function",
        "(define (step) (define s (sentinel)) (define own (lambda (x) (+ x 1))) \
           (define p (partial own)) (define q (compose p own)) (define r (memoize q)) \
           (each-of (list 1) r))",
    ),
    (
        "a function that calls a function of its own, as the last call",
        "(define (step) (define s (sentinel)) \
           (define f (lambda (x) (begin (define g (lambda () (+ x 1))) (g)))) (f 1))",
    ),
    (
        "the same, where the inner one reads a name of the outer scope",
        "(define (step) (define s (sentinel)) (define b (list 1 2)) \
           (define f (lambda (x) (begin (define g (lambda () (+ x (length b)))) (g)))) (f 1))",
    ),
    (
        "a function out of a map, by a name of its own, as the last call",
        "(define (step) (define s (sentinel)) (define b (list 1 2)) \
           (define e (hash-map :f (lambda () (length b)))) \
           (define g (hash-map-get e :f)) (g))",
    ),
    (
        "the same with a large value in the scope",
        "(define (step) (define s (sentinel)) (define b (range 0 600)) \
           (define e (hash-map :f (lambda () (length b)))) \
           (define g (hash-map-get e :f)) (g))",
    ),
    (
        "a function beside a list of 600 lists that a map also holds",
        "(define (step) (define s (sentinel)) \
           (define b (map (lambda (x) (list x)) (range 0 600))) \
           (define m (hash-map :go (lambda (x) (+ x (length b))) :rows b)) \
           (define go (hash-map-get m :go)) (define r (go 1)) r)",
    ),
    (
        "a function returned, used and dropped",
        "(define (make) (define s (sentinel)) (define own (lambda (x) (+ x 1))) \
           (lambda (x) (own x))) \
         (define (step) ((make) 1))",
    ),
];

#[test]
fn a_scope_is_freed_when_its_call_ends_whatever_holds_its_functions() {
    let mut kept = Vec::new();
    for on in BOTH {
        for (name, define) in SHAPES {
            let mut p = Program::new(on);
            p.run(HELPERS);
            p.run(define);
            p.run("(define (drive n) (if (= n 0) 0 (begin (step) (drive (- n 1)))))");
            p.run(&format!("(drive {CALLS})"));
            let live = CALLS - p.freed();
            if live > 0 {
                kept.push(format!(
                    "{on:?}: {name}: {live} of {CALLS} scopes still live"
                ));
            }
        }
    }
    assert!(kept.is_empty(), "\n{}", kept.join("\n"));
}

#[test]
fn a_scope_is_freed_in_a_fork_and_when_a_function_it_was_given_makes_the_call() {
    let mut kept = Vec::new();
    for on in BOTH {
        for forked in [false, true] {
            for (name, define) in SHAPES {
                let parent = Program::new(on);
                let mut p = if forked { parent.fork() } else { parent };
                p.run(HELPERS);
                p.run(define);
                p.run(
                    "(define (again n f) (if (= n 0) 0 (begin (f n) (again (- n 1) f)))) \
                     (define (one i) (step))",
                );
                p.run(&format!("(again {CALLS} one)"));
                let live = CALLS - p.freed();
                if live > 0 {
                    kept.push(format!(
                        "{on:?}, forked {forked}: {name}: {live} of {CALLS} scopes still live"
                    ));
                }
            }
        }
    }
    assert!(kept.is_empty(), "\n{}", kept.join("\n"));
}

#[test]
fn a_loop_of_last_calls_holds_a_bounded_number_of_dead_scopes() {
    for on in BOTH {
        let mut p = Program::new(on);
        p.run(
            "(define (turn n f) (define s (sentinel)) (define own (lambda (x) (+ x 1))) \
               (if (= n 0) 0 (turn (- n 1) (lambda (x) (own x)))))",
        );
        let mut live = Vec::new();
        for turns in [CALLS, 4 * CALLS] {
            let before = p.freed();
            p.run(&format!("(define at-end (turn {turns} 0))"));
            live.push(turns + 1 - (p.freed() - before));
        }
        assert!(
            live.iter().all(|n| *n <= 1),
            "{on:?}: scopes live after the loop: {live:?}"
        );
    }
}

const HELD: &[(&str, &str)] = &[
    (
        "a map of functions",
        "(define kept (hash-map :go (lambda (x) (all x))))",
    ),
    (
        "a map in a map",
        "(define kept (hash-map :in (hash-map :go (lambda (x) (all x)))))",
    ),
    ("a list of named functions", "(define kept (list all all))"),
    ("a cell", "(define kept (cell (lambda (x) (all x))))"),
    ("partial", "(define kept (partial all))"),
    ("compose", "(define kept (compose all all))"),
    ("memoize", "(define kept (memoize all))"),
    (
        "what a function with a local function returned",
        "(define (make) (define own (lambda (x) (all x))) (hash-map :go (lambda (x) (own x)))) \
         (define kept (make))",
    ),
];

#[test]
fn a_program_is_freed_with_its_interpreter_whatever_its_names_hold() {
    let mut kept = Vec::new();
    for on in BOTH {
        let base = Program::new(on);
        for (name, define) in HELD {
            for forked_again in [false, true] {
                let before = base.freed();
                let mut p = base.fork();
                p.run("(define s (sentinel)) (define (all x) (+ x 1))");
                p.run(define);
                if forked_again {
                    let mut test = p.fork();
                    test.run("(define local (hash-map :go (lambda (x) (all x)))) (all 1)");
                }
                drop(p);
                if base.freed() != before + 1 {
                    kept.push(format!("{on:?}: {name} (forked: {forked_again})"));
                }
            }
        }
    }
    assert!(kept.is_empty(), "programs still live:\n{}", kept.join("\n"));
}

#[test]
fn a_program_that_failed_is_freed_too() {
    for on in BOTH {
        let base = Program::new(on);
        let mut p = base.fork();
        p.run("(define s (sentinel)) (define (all x) (+ x 1))");
        p.run("(define kept (hash-map :go (lambda (x) (all x))))");
        let why = p.try_run(
            "(define (bad) (define own (lambda (x) (throw (ex-info \"no\" (list :f all))))) \
               (map (lambda (x) (own x)) (list 1))) (bad)",
        );
        assert!(why.is_err(), "{on:?}: it must fail");
        drop(p);
        assert_eq!(base.freed(), 1, "{on:?}: the program outlived its failure");
    }
}

const CHURN: &str = "(define (noise) (define own (lambda (x) (+ x 1))) (lambda (x) (own x))) \
                     (define (churn n) (if (= n 0) 0 (begin ((noise) 1) (churn (- n 1))))) \
                     (churn 500)";

const LIVE: &[(&str, &str, &str, &str)] = &[
    (
        "a function returned",
        "(define (make k) (define own (lambda (x) (+ x k))) (lambda (x) (own x))) \
         (define kept (make 10))",
        "(kept 1)",
        "11",
    ),
    (
        "one stored in a cell",
        "(define box (cell 0)) \
         (define (fill k) (define own (lambda (x) (+ x k))) (cell-put box (lambda (x) (own x)))) \
         (fill 10)",
        "((cell-get box) 1)",
        "11",
    ),
    (
        "one stored in a cell by the last call",
        "(define box (cell 0)) (define (put-it f) (cell-put box f)) \
         (define (fill k) (define own (lambda (x) (+ x k))) (put-it (lambda (x) (own x)))) \
         (fill 10)",
        "((cell-get box) 1)",
        "11",
    ),
    (
        "one in a map that was changed after",
        "(define (make k) (define own (lambda (x) (+ x k))) (hash-map :go (lambda (x) (own x)))) \
         (define one (make 10)) (define two (hash-map-set one :more 1)) (define one 0)",
        "((hash-map-get two :go) 1)",
        "11",
    ),
    (
        "one in two lists that share their ends",
        "(define (make k) (define own (lambda (x) (+ x k))) (list (lambda (x) (own x)) 2 3)) \
         (define one (make 10)) (define two (append one (list 4))) (define one 0)",
        "((car two) 1)",
        "11",
    ),
    (
        "one returned from beside a list of 600 lists that a map also holds",
        "(define (make k) (define b (map (lambda (x) (list x)) (range 0 600))) \
           (define own (lambda (x) (+ x k (length b)))) (define m (hash-map :go own :rows b)) \
           (lambda (x) ((hash-map-get m :go) x))) \
         (define kept (make 10))",
        "(kept 1)",
        "611",
    ),
    (
        "one at the end of a list of 600 lists that outlives the scope",
        "(define (make k) (define own (lambda (x) (+ x k))) \
           (define b (append (map (lambda (x) (list x)) (range 0 600)) (list (lambda (x) (own x))))) \
           (define m (hash-map :go own :rows b)) b) \
         (define kept (make 10))",
        "((car (reverse kept)) 1)",
        "11",
    ),
    (
        "one that waits in a delay",
        "(define (make k) (define own (lambda (x) (+ x k))) (delay (own 1))) \
         (define kept (make 10))",
        "(force kept)",
        "11",
    ),
    (
        "one in a fiber that has not run",
        "(define (make k) (define own (lambda (x) (+ x k))) (go (lambda () (own 1)))) \
         (define kept (make 10))",
        "(begin (go-run kept) (go-result kept))",
        "11",
    ),
    (
        "one in a host value the evaluator cannot see into, beside its name",
        "(define (make k) (define own (lambda (x) (+ x k))) \
           (list (opaque own) (lambda (x) (own x)))) \
         (define kept (make 10))",
        "((car (cdr kept)) 1)",
        "11",
    ),
    (
        "two that call each other",
        "(define (make k) \
           (define ev (lambda (n) (if (= n 0) k (od (- n 1))))) \
           (define od (lambda (n) (if (= n 0) 0 (ev (- n 1))))) ev) \
         (define kept (make 10))",
        "(kept 4)",
        "10",
    ),
    (
        "one that calls itself through its cell",
        "(define (make k) (define c (cell 0)) \
           (cell-put c (lambda (n) (if (= n 0) k ((cell-get c) (- n 1))))) (cell-get c)) \
         (define kept (make 10))",
        "(kept 5)",
        "10",
    ),
    (
        "one of two from the same scope, when the other is dropped",
        "(define (make k) (define own (lambda (x) (+ x k))) \
           (list (lambda (x) (own x)) (lambda (x) (own (own x))))) \
         (define both (make 10)) (define kept (car (cdr both))) (define both 0)",
        "(kept 1)",
        "21",
    ),
    (
        "one an error carried out",
        "(define (bad k) (define own (lambda (x) (+ x k))) \
           (throw (ex-info \"no\" (list :f (lambda (x) (own x)))))) \
         (define kept (try (bad 10) (catch (e) (error-data-get e :f))))",
        "(kept 1)",
        "11",
    ),
    (
        "one handed along a thousand last calls",
        "(define (along n f) (if (= n 0) f (along (- n 1) f))) \
         (define (start k) (define own (lambda (x) (+ x k))) (along 1000 (lambda (x) (own x)))) \
         (define kept (start 10))",
        "(kept 1)",
        "11",
    ),
    (
        "a chain, each made by the one before",
        "(define (wrap f n) (define own (lambda (x) (+ 1 (f x)))) \
           (if (= n 0) f (wrap (lambda (x) (own x)) (- n 1)))) \
         (define kept (wrap (lambda (x) x) 200))",
        "(kept 1)",
        "201",
    ),
];

#[test]
fn a_function_that_outlives_its_scope_still_finds_its_names() {
    for on in BOTH {
        for (name, define, ask, answer) in LIVE {
            if matches!(on, On::Vm) && define.contains("(delay ") {
                continue;
            }
            let mut p = Program::new(on);
            p.run(define);
            for _ in 0..3 {
                p.run(CHURN);
                let got = p.run(ask);
                assert_eq!(got, *answer, "{on:?}: {name}");
            }
        }
    }
}

#[test]
fn five_hundred_live_functions_survive_every_look() {
    for on in BOTH {
        let mut p = Program::new(on);
        p.run(
            "(define (make k) (define own (lambda (x) (+ x k))) (lambda (x) (own x))) \
             (define (many n acc) (if (= n 0) acc (many (- n 1) (cons (make n) acc)))) \
             (define all (many 500 (list)))",
        );
        p.run(CHURN);
        assert_eq!(
            p.run("(reduce + 0 (map (lambda (f) (f 0)) all))"),
            "125250",
            "{on:?}"
        );
    }
}

#[test]
fn a_function_the_host_keeps_works_after_its_interpreter_is_dropped() {
    for on in BOTH {
        let mut base = Program::new(on);
        let mut p = base.fork();
        let kept = p
            .try_run(
                "(define (add x) (+ x 10)) (define table (hash-map :add add)) \
                 (define (make) (define own (lambda (x) (add x))) (lambda (x) (own x))) (make)",
            )
            .expect("runs");
        drop(p);
        base.run(CHURN);
        let got = base
            .interp
            .apply_external_value(&kept, vec![Value::Int(1)], &mut (), Span::synthetic())
            .expect("the function still finds its names");
        assert_eq!(format!("{got}"), "11", "{on:?}");
    }
}

#[test]
fn a_fork_still_reads_the_names_of_a_dropped_parent() {
    for on in BOTH {
        let base = Program::new(on);
        let mut parent = base.fork();
        parent.run("(define table (hash-map :go (lambda (x) (+ x 10))))");
        let mut child = parent.fork();
        drop(parent);
        assert_eq!(child.run("((hash-map-get table :go) 1)"), "11", "{on:?}");
    }
}

const HIDDEN: &str = "(define s (sentinel)) (define (all x) (+ x 1)) \
                      (define kept (opaque (lambda (x) (all x))))";

#[test]
fn ending_a_program_frees_what_a_host_value_hides() {
    for on in BOTH {
        let base = Program::new(on);
        let mut dropped = base.fork();
        dropped.run(HIDDEN);
        drop(dropped);
        assert_eq!(base.freed(), 0, "{on:?}: a drop must not guess");

        let mut ended = base.fork();
        ended.run(HIDDEN);
        ended.interp.end();
        assert_eq!(base.freed(), 1, "{on:?}: the program is over");
    }
}

#[test]
fn ending_a_program_leaves_what_it_was_forked_from() {
    for on in BOTH {
        let mut base = Program::new(on);
        base.run("(define (add x) (+ x 10)) (define table (hash-map :add add))");
        let mut p = base.fork();
        p.run("(define (add x) (+ x 20)) (add 1)");
        p.interp.end();
        assert_eq!(base.run("((hash-map-get table :add) 1)"), "11", "{on:?}");
        assert_eq!(base.run("(add 1)"), "11", "{on:?}");
    }
}
