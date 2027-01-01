//! A function stops in the middle and goes on later, at any depth of calls the
//! VM runs, and each place it cannot stop is refused by name.

use tatara_lisp_eval::{install_full_stdlib_with, read_spanned, Interpreter, Value};

fn told(src: &str) -> Result<Value, String> {
    let src = &format!("(define nil (if #f 1)) {src}");
    let mut i: Interpreter<()> = Interpreter::new();
    install_full_stdlib_with(&mut i, &mut ());
    let vm = i
        .eval_program_vm(&read_spanned(src).unwrap(), &mut ())
        .map_err(|e| e.to_string());
    let mut i: Interpreter<()> = Interpreter::new();
    install_full_stdlib_with(&mut i, &mut ());
    let walker = i
        .eval_program(&read_spanned(src).unwrap(), &mut ())
        .map_err(|e| e.to_string());
    if let (Ok(vm), Ok(walker)) = (&vm, &walker) {
        assert_eq!(vm.to_string(), walker.to_string(), "{src}");
    }
    assert_eq!(vm.is_ok(), walker.is_ok(), "{src}: {vm:?} {walker:?}");
    vm
}

fn says(src: &str) -> String {
    told(src)
        .unwrap_or_else(|e| panic!("{src}: {e}"))
        .to_string()
}

fn refuses(src: &str) -> String {
    told(src).err().unwrap_or_else(|| panic!("{src} answered"))
}

const PAIR: &str = "
(define seen (list))
(define (note x) (set! seen (append seen (list x))))
(define (deep n) (if (= n 0) (coroutine-yield 1) (+ 0 (deep (- n 1)))))
";

#[test]
fn a_value_goes_out_and_one_comes_in_at_each_stop() {
    assert_eq!(
        says(
            "(define c (coroutine (lambda (a) (let ((b (coroutine-yield (+ a 1)))) (let ((d (coroutine-yield (* b 2)))) (+ a b d))))))
             (list (coroutine-resume c 1) (coroutine-done? c) (coroutine-resume c 10) (coroutine-resume c 100) (coroutine-done? c))"
        ),
        "(2 #f 20 111 #t)"
    );
}

#[test]
fn it_stops_under_many_calls_and_in_a_handler_and_keeps_both() {
    assert_eq!(
        says(&format!(
            "{PAIR}(define c (coroutine (lambda () (try (begin (note (deep 500)) (throw (ex-info \"x\" (list)))) (catch (e) (note (coroutine-yield 2)) 3)))))
             (list (coroutine-resume c nil) (coroutine-resume c 7) (coroutine-resume c 8) seen)"
        )),
        "(1 2 3 (7 8))"
    );
}

#[test]
fn two_take_turns_and_share_what_they_captured() {
    assert_eq!(
        says(&format!(
            "{PAIR}(define (worker name) (coroutine (lambda () (note name) (coroutine-yield nil) (note name) (coroutine-yield nil) (note name))))
             (define a (worker 1)) (define b (worker 2))
             (coroutine-resume a nil) (coroutine-resume b nil) (coroutine-resume a nil) (coroutine-resume b nil) (coroutine-resume a nil) (coroutine-resume b nil)
             (list seen (coroutine-done? a) (coroutine-done? b))"
        )),
        "((1 2 1 2 1 2) #t #t)"
    );
}

#[test]
fn one_runs_another_inside_and_each_hands_to_its_own_resumer() {
    assert_eq!(
        says(
            "(define inner (coroutine (lambda () (coroutine-yield 1) 2)))
             (define outer (coroutine (lambda () (coroutine-yield (+ 10 (coroutine-resume inner nil))) (+ 20 (coroutine-resume inner nil)))))
             (list (coroutine-resume outer nil) (coroutine-resume outer nil) (coroutine-done? inner))"
        ),
        "(11 22 #t)"
    );
}

#[test]
fn a_function_the_tree_walker_made_stops_too_and_keeps_its_own_variables() {
    assert_eq!(
        says(
            "(define make (eval '(lambda (stop) (let* ((n 0) (bump 0)) (begin (set! bump (lambda () (begin (set! n (+ n 1)) (stop n) (bump)))) bump)))))
             (define c (coroutine (make (lambda (x) (coroutine-yield x)))))
             (list (coroutine-resume c nil) (coroutine-resume c nil) (coroutine-resume c nil))"
        ),
        "(1 2 3)"
    );
}

#[test]
fn a_change_in_a_coroutine_is_seen_by_the_closure_beside_it() {
    assert_eq!(
        says(
            "(define pair (eval '(let ((n 1)) (list (lambda () (begin (set! n (+ n 1)) (coroutine-yield n) (set! n (* n 10)) n)) (lambda () n)))))
             (define c (coroutine (car pair)))
             (define look (car (cdr pair)))
             (list (coroutine-resume c nil) (look) (coroutine-resume c nil) (look))"
        ),
        "(2 2 20 20)"
    );
}

#[test]
fn a_name_in_one_functions_scope_is_not_seen_by_the_next() {
    assert_eq!(
        says(
            "(define x 1)
             (define (outside) x)
             (define inner (eval '(let ((x 50)) (lambda () (begin (coroutine-yield (+ x (outside))) (apply (lambda (y) (+ y (outside) x)) (list 100)))))))
             (define c (coroutine inner))
             (list (coroutine-resume c nil) (coroutine-resume c nil))"
        ),
        "(51 151)"
    );
}

#[test]
fn an_error_leaves_through_the_resume_and_ends_it() {
    assert_eq!(
        says(
            "(define c (coroutine (lambda () (coroutine-yield 1) (throw (ex-info \"gone\" (list))))))
             (coroutine-resume c nil)
             (list (try (coroutine-resume c nil) (catch (e) (error-message e))) (coroutine-done? c))"
        ),
        "(\"gone\" #t)"
    );
}

#[test]
fn every_wrong_use_is_refused_by_name() {
    assert!(refuses("(coroutine-yield 1)").contains("outside of a coroutine"));
    assert!(refuses("(map (lambda (x) (coroutine-yield x)) (list 1))").contains("coroutine-yield"));
    assert!(refuses(
        "(coroutine-resume (coroutine (lambda () (map (lambda (x) (coroutine-yield x)) (list 1)))) nil)"
    )
    .contains("cannot be set aside"));
    assert!(refuses("(coroutine 1)").contains("takes a function"));
    assert!(refuses("(coroutine car)").contains("not a built-in"));
    assert!(refuses("(coroutine (eval '(lambda () (eval '1))))").contains("only the tree-walker"));
    assert!(refuses("(coroutine-resume 1 nil)").contains("coroutine"));
    let over =
        "(define c (coroutine (lambda () 1))) (coroutine-resume c nil) (coroutine-resume c nil)";
    assert!(refuses(over).contains("has ended"));
    let own = "(define c nil) (set! c (coroutine (lambda () (coroutine-resume c nil)))) (coroutine-resume c nil)";
    assert!(refuses(own).contains("runs already"));
}

#[test]
fn a_hundred_thousand_turns_hold_no_more_than_the_first() {
    assert_eq!(
        says(
            "(define (spin n) (begin (coroutine-yield n) (spin (+ n 1))))
             (define c (coroutine spin))
             (define (drive k) (if (= k 0) (coroutine-resume c nil) (begin (coroutine-resume c nil) (drive (- k 1)))))
             (coroutine-resume c 0)
             (drive 100000)"
        ),
        "100001"
    );
}

#[test]
fn a_host_value_is_equal_to_itself_alone() {
    assert_eq!(
        says(
            "(define c (coroutine (lambda (x) x)))
             (list (equal? c c) (equal? (list c) (list c)) (equal? c (coroutine (lambda (x) x))))"
        ),
        "(#t #t #f)"
    );
}
