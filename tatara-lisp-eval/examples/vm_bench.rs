use std::time::Instant;

use tatara_lisp_eval::{install_full_stdlib_with, read_spanned, Interpreter, Value};

const PROGRAMS: [(&str, &str); 5] = [
    (
        "fib",
        "(define (fib n) (if (< n 2) n (+ (fib (- n 1)) (fib (- n 2))))) (fib 27)",
    ),
    (
        "loop",
        "(define (walk i acc) (if (= i 0) acc (walk (- i 1) (+ acc (* i 2))))) (walk 1000000 0)",
    ),
    (
        "branch",
        "(define (walk i acc) (if (= i 0) acc (if (= (modulo i 3) 0) (walk (- i 1) (+ acc (* i 2))) (if (= (modulo i 5) 1) (walk (- i 1) (- acc i)) (walk (- i 1) (+ acc 1)))))) (walk 1000000 0)",
    ),
    (
        "floats",
        "(define (area i n s) (if (= i n) s (area (+ i 1) n (+ s (/ 4.0 (+ 1.0 (* (* (+ i 0.5) 0.000001) (* (+ i 0.5) 0.000001)))))))) (area 0 300000 0.0)",
    ),
    (
        "closure",
        "(define (each f i) (if (= i 0) 0 (begin (f i) (each f (- i 1))))) (let ((k 3)) (each (lambda (x) (* x k)) 500000))",
    ),
];

fn run(src: &str) -> (Value, f64) {
    let mut interp: Interpreter<()> = Interpreter::new();
    install_full_stdlib_with(&mut interp, &mut ());
    interp
        .set_budget(tatara_lisp_eval::vm::Budget::tree_walker_default())
        .expect("budget");
    let forms = read_spanned(src).expect("read");
    let start = Instant::now();
    let value = interp.eval_program_vm(&forms, &mut ()).expect("eval");
    (value, start.elapsed().as_secs_f64() * 1000.0)
}

fn main() {
    let rounds: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    let only = std::env::args().nth(2);
    for (name, src) in PROGRAMS {
        if only.as_deref().is_some_and(|o| o != name) {
            continue;
        }
        let mut best = f64::MAX;
        let mut answer = Value::Nil;
        for _ in 0..rounds {
            let (value, ms) = run(src);
            best = best.min(ms);
            answer = value;
        }
        println!("{name}\t{best:.1} ms\t{answer:?}");
    }
}
