//! What ending a scope costs: a small program, and loops that only call.
//!
//! `cargo run --release --example scope_cost` prints one line for each case
//! and executor, the least time of nine runs. It uses only what older versions
//! have too, so the same file measures a change before and after. An argument
//! picks the cases whose executor and name, as `vm fib 24`, contain it, so the
//! peak memory of the process, printed last where the system tells it, is that
//! of one case.

use std::time::Instant;

use tatara_lisp_eval::{install_full_stdlib_with, read_spanned, Interpreter};

const CASES: &[(&str, &str, &str)] = &[
    ("a small program", "(define (inc x) (+ x 1))", "(inc 1)"),
    (
        "200000 plain calls",
        "(define (inc x) (+ x 1)) (define (go-on n) (if (= n 0) 0 (begin (inc n) (go-on (- n 1)))))",
        "(go-on 200000)",
    ),
    (
        "fib 24",
        "(define (fib n) (if (< n 2) n (+ (fib (- n 1)) (fib (- n 2)))))",
        "(fib 24)",
    ),
    (
        "50000 calls that bind a local function",
        "(define (f x) (define own (lambda (y) (+ y x))) (own 1)) \
         (define (go-on n) (if (= n 0) 0 (begin (f n) (go-on (- n 1)))))",
        "(go-on 50000)",
    ),
    (
        "50000 calls that hand a lambda to the last call",
        "(define (use f) (f 1)) \
         (define (f x) (define own (lambda (y) (+ y x))) (use (lambda (y) (own y)))) \
         (define (go-on n) (if (= n 0) 0 (begin (f n) (go-on (- n 1)))))",
        "(go-on 50000)",
    ),
    (
        "20000 calls that hand a lambda to a function that maps it",
        "(define (each-of xs f) (map f xs)) \
         (define (f x) (define own (lambda (y) (+ y x))) (each-of (list 1 2) (lambda (y) (own y)))) \
         (define (go-on n) (if (= n 0) 0 (begin (f n) (go-on (- n 1)))))",
        "(go-on 20000)",
    ),
    (
        "20000 functions that live on",
        "(define (make k) (define own (lambda (y) (+ y k))) (lambda (y) (own y))) \
         (define (go-on n acc) (if (= n 0) (length acc) (go-on (- n 1) (cons (make n) acc))))",
        "(go-on 20000 (list))",
    ),
    (
        "a chain of 5000 functions, each around the last",
        "(define (go-on n f) (if (= n 0) 0 (go-on (- n 1) (lambda (x) (+ 1 (f x))))))",
        "(go-on 5000 (lambda (x) x))",
    ),
    (
        "10000 calls beside a map of 2000 rows",
        "(define rows (map (lambda (i) (hash-map :id i :name (list i i))) (range 0 2000))) \
         (define (f r) (define own (lambda (y) (length r))) (own 1)) \
         (define (go-on n) (if (= n 0) 0 (begin (f rows) (go-on (- n 1)))))",
        "(go-on 10000)",
    ),
];

fn main() {
    let wanted = std::env::args().nth(1).unwrap_or_default();
    let mut base: Interpreter<()> = Interpreter::new();
    install_full_stdlib_with(&mut base, &mut ());
    for (name, define, ask) in CASES {
        let define = read_spanned(define).expect("reads");
        let ask = read_spanned(ask).expect("reads");
        for vm in [false, true] {
            let on = if vm { "vm" } else { "walker" };
            if !format!("{on} {name}").contains(&wanted) {
                continue;
            }
            let best = (0..9)
                .map(|_| {
                    let began = Instant::now();
                    let mut program = base.fork();
                    for forms in [&define, &ask] {
                        let ran = if vm {
                            program.eval_program_vm(forms, &mut ())
                        } else {
                            program.eval_program(forms, &mut ())
                        };
                        ran.expect("runs");
                    }
                    drop(program);
                    began.elapsed()
                })
                .min()
                .expect("nine runs");
            println!("{:>12.3} ms  {on:6}  {name}", best.as_secs_f64() * 1e3);
        }
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    if let Some(peak) = status.lines().find(|l| l.starts_with("VmHWM")) {
        println!("{peak}");
    }
}
