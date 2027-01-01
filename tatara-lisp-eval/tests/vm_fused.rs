use std::sync::Arc;

use tatara_lisp_eval::vm::{compile_program, Budget, Parked, Progress, Vm};
use tatara_lisp_eval::{install_full_stdlib_with, read_spanned, Interpreter, Value};

fn outcome(src: &str, fused: bool, budget: Budget) -> (String, usize) {
    let mut i: Interpreter<()> = Interpreter::new();
    install_full_stdlib_with(&mut i, &mut ());
    i.set_fused(fused);
    i.set_budget(budget).expect("no quantum");
    let forms = read_spanned(src).expect("reads");
    let text = match i.eval_program_vm(&forms, &mut ()) {
        Ok(v) => format!("ok {v}"),
        Err(e) => format!("err {e:?}"),
    };
    (text, i.steps_spent())
}

fn agree_under(src: &str, budget: Budget) -> String {
    let plain = outcome(src, false, budget);
    let fused = outcome(src, true, budget);
    assert_eq!(plain, fused, "plain and fused disagree on {src}");
    fused.0
}

fn agree(src: &str) -> String {
    agree_under(src, Budget::tree_walker_default())
}

const PROGRAMS: [&str; 21] = [
    "(define (fib n) (if (< n 2) n (+ (fib (- n 1)) (fib (- n 2))))) (fib 15)",
    "(define (walk i acc) (if (= i 0) acc (walk (- i 1) (+ acc (* i 2))))) (walk 500 0)",
    "(define (f a b) (/ a b)) (list (f 6 3) (f 7 2) (f 1.5 0.5))",
    "(define (f a b) (/ a b)) (f 1 0)",
    "(define (f a b) (/ a b)) (f 1.0 0.0)",
    "(define (f a) (modulo a 3)) (list (f -7) (f 7))",
    "(define (f a) (* a a)) (f 9223372036854775807)",
    "(define (f a) (+ a 1)) (f \"text\")",
    "(define (f a) (+ 1 (g a))) (define (g a) (throw (error :no \"no\" (list a)))) (try (f 1) (catch (e) 7))",
    "(define (even n) (if (= n 0) #t (odd (- n 1)))) (define (odd n) (if (= n 0) #f (even (- n 1)))) (even 101)",
    "(define (f n) (let ((g (lambda (x) (+ x n)))) (g (* n 2)))) (f 5)",
    "(define (f a) (- a)) (define (g a b c) (+ a b c)) (+ (f 3) (g 1 2 3))",
    "(define (each f i) (if (= i 0) 0 (begin (f i) (each f (- i 1))))) (let ((k 3)) (each (lambda (x) (* x k)) 9))",
    "(define (turn a b n) (if (= n 0) (list a b) (turn b a (- n 1)))) (list (turn '(1) \"two\" 7) (turn 1 2 7))",
    "(define (depth xs n) (if (= n 0) (length xs) (+ 1 (depth xs (- n 1))))) (depth '(1 2 3) 9)",
    "(define (wide a b c d) (if (= a 0) (list b c d) (thin (- a 1) b))) (define (thin a b) (let ((x a) (y b)) (wide x y x a))) (wide 9 '(8) 7 6)",
    "(define (call f x) (f x)) (list (call (lambda (x) (+ x 1)) 2) (call length '(1 2)) (try (call 7 1) (catch (e) :no)))",
    "(define (f n) (if (= n 0) (throw (error :end \"end\" (list n))) (+ 1 (f (- n 1))))) (list (try (f 5) (catch (e) 7)) (f 3))",
    "(define (count n) (let ((seen 0)) (define (go i) (if (= i 0) seen (begin (set! seen (+ seen i)) (go (- i 1))))) (go n))) (count 12)",
    "(define (g xs b) (if b (length xs) 0)) (define (f xs n) (- 100 (g xs (< n 2.5)))) (f '(1 2) 1)",
    "(define (f n k) (if (= n 0) (k 1) (f (- n 1) (lambda (v) (k (* v n)))))) (f 6 (lambda (v) v))",
];

#[test]
fn fused_and_plain_give_one_answer_and_one_count() {
    for src in PROGRAMS {
        agree(src);
    }
}

#[test]
fn a_budget_that_ends_inside_a_group_ends_at_the_same_instruction() {
    for src in PROGRAMS {
        for fuel in 1..120 {
            agree_under(
                src,
                Budget {
                    fuel: Some(fuel),
                    ..Budget::tree_walker_default()
                },
            );
        }
        for depth in 1..14 {
            agree_under(
                src,
                Budget {
                    max_depth: Some(depth),
                    ..Budget::tree_walker_default()
                },
            );
        }
    }
}

#[test]
fn an_operator_rebound_between_two_calls_is_read_again() {
    let src =
        "(define (f a b) (- a b)) (define one (f 5 3)) (define (- a b) 99) (list one (f 5 3))";
    assert_eq!(agree(src), "ok (2 99)");
}

#[test]
fn an_operator_rebound_while_its_operands_run_is_the_one_first_read() {
    let src =
        "(define (swap) (begin (set! + -) 3)) (define (f a) (+ a (swap))) (list (f 10) (f 10))";
    assert_eq!(agree(src), "ok (13 7)");
}

#[test]
fn a_function_rebound_inside_its_own_loop_is_read_again() {
    let src = "(define (f n) (if (= n 0) :old (f (- n 1)))) (define (g n) (begin (set! f (lambda (n) :new)) (f n))) (list (f 3) (g 3))";
    assert_eq!(agree(src), "ok (:old :new)");
}

#[test]
fn a_seeded_corpus_of_expressions_agrees() {
    let mut state: u64 = 0x5eed_0000_0000_00f5;
    let mut next = move |n: u64| {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        (state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 33) % n
    };
    fn grow(next: &mut impl FnMut(u64) -> u64, deep: u64) -> String {
        const OPS: [&str; 11] = ["+", "-", "*", "/", "modulo", "<", ">", "<=", ">=", "=", "+"];
        const LEAVES: [&str; 9] = [
            "a",
            "b",
            "c",
            "0",
            "3",
            "-1",
            "2.5",
            "9223372036854775807",
            "#t",
        ];
        if deep == 0 || next(4) == 0 {
            return LEAVES[next(9) as usize].to_string();
        }
        if next(6) == 0 {
            let (t, x, y) = (
                grow(next, deep - 1),
                grow(next, deep - 1),
                grow(next, deep - 1),
            );
            return format!("(if {t} {x} {y})");
        }
        if next(8) == 0 {
            return format!("(id {})", grow(next, deep - 1));
        }
        let (x, y) = (grow(next, deep - 1), grow(next, deep - 1));
        format!("({} {x} {y})", OPS[next(11) as usize])
    }
    let mut answered = 0;
    for _ in 0..1500 {
        let body = grow(&mut next, 5);
        let src = format!("(define (id x) x) (define (f a b c) {body}) (f 7 -2 0.5)");
        if agree(&src).starts_with("ok") {
            answered += 1;
        }
    }
    assert!(answered > 300, "only {answered} of the corpus had a value");
}

fn in_slices(src: &str, fused: bool, quantum: usize, moved: bool) -> (String, usize) {
    let mut i: Interpreter<()> = Interpreter::new();
    install_full_stdlib_with(&mut i, &mut ());
    i.set_fused(fused);
    let forms = read_spanned(src).expect("reads");
    let expanded = i.expand_program(&forms, &mut ()).expect("expands");
    let chunk = Arc::new(compile_program(&expanded).expect("compiles"));
    let budget = Budget {
        quantum: Some(quantum),
        ..Budget::default()
    };
    let mut vm = Vm::with_budget(budget);
    let mut slices = 0;
    loop {
        match vm.resume(Arc::clone(&chunk), &mut i, &mut ()) {
            Ok(Progress::Done(v)) => return (format!("ok {v}"), slices),
            Ok(Progress::Yielded) => slices += 1,
            Ok(Progress::Blocked) => panic!("nothing here waits"),
            Err(e) => return (format!("err {e:?}"), slices),
        }
        if moved {
            let wire = serde_json::to_string(&vm.parked(&chunk).expect("parks")).expect("writes");
            let back: Parked = serde_json::from_str(&wire).expect("reads back");
            vm = Vm::from_parked(&back, &chunk, &i, budget).expect("resumes");
        }
    }
}

#[test]
fn every_quantum_yields_at_the_same_places_fused_and_plain() {
    for src in PROGRAMS {
        for quantum in 1..24 {
            assert_eq!(
                in_slices(src, false, quantum, false),
                in_slices(src, true, quantum, false),
                "quantum {quantum} of {src}"
            );
        }
    }
}

#[test]
fn a_run_parked_inside_a_held_operation_goes_on_from_its_written_form() {
    for src in [
        PROGRAMS[2],
        PROGRAMS[5],
        PROGRAMS[12],
        PROGRAMS[14],
        "(define (fib n) (if (< n 2) n (+ (fib (- n 1)) (fib (- n 2))))) (fib 7)",
    ] {
        for quantum in 1..12 {
            assert_eq!(
                in_slices(src, false, quantum, true).0,
                in_slices(src, true, quantum, true).0,
                "quantum {quantum} of {src}"
            );
        }
    }
}

#[test]
fn a_loop_sees_what_another_thread_defines_while_it_turns() {
    let mut parent: Interpreter<()> = Interpreter::new();
    install_full_stdlib_with(&mut parent, &mut ());
    let spin = read_spanned("(define (spin n) (if (= n -1) 0 (spin (+ n 1))))");
    parent
        .eval_program_vm(&spin.expect("reads"), &mut ())
        .expect("defines");
    let mut child = parent.fork();
    child
        .set_budget(Budget {
            fuel: Some(400_000_000),
            ..Budget::tree_walker_default()
        })
        .expect("no quantum");
    let (going, started) = std::sync::mpsc::channel();
    let turning = std::thread::spawn(move || {
        let call = read_spanned("(spin 0)").expect("reads");
        going.send(()).expect("the parent waits");
        child
            .eval_program_vm(&call, &mut ())
            .map(|v| v.to_string())
            .map_err(|e| format!("{e:?}"))
    });
    started.recv().expect("the child started");
    std::thread::sleep(std::time::Duration::from_millis(50));
    let stop = read_spanned("(lambda (n) :stopped)").expect("reads");
    let stop: Value = parent.eval_program_vm(&stop, &mut ()).expect("makes");
    parent.define_global("spin", stop);
    assert_eq!(turning.join().expect("ends"), Ok(":stopped".to_string()));
}
