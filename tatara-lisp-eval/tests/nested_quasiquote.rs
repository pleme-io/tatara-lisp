use tatara_lisp_eval::{install_full_stdlib_with, read_spanned, EvalError, Interpreter, Value};

fn fresh() -> Interpreter<()> {
    let mut i: Interpreter<()> = Interpreter::new();
    install_full_stdlib_with(&mut i, &mut ());
    i
}

fn outcome(r: Result<Value, EvalError>) -> String {
    match r {
        Ok(v) => format!("ok {v}"),
        Err(e) => format!("err {}", e.short_message()),
    }
}

fn both(src: &str) -> String {
    let forms = read_spanned(src).expect("reads");
    let walker = outcome(fresh().eval_program(&forms, &mut ()));
    let vm = outcome(fresh().eval_program_vm(&forms, &mut ()));
    assert_eq!(walker, vm, "walker and vm disagree on {src}");
    walker
}

#[test]
fn a_nested_quasiquote_is_a_list() {
    assert_eq!(
        both("(define x 2) `(a `(b ,x))"),
        "ok (a (quasiquote (b (unquote x))))"
    );
    assert_eq!(
        both("(define x 2) (car (car (cdr `(a `(b ,x)))))"),
        "ok quasiquote"
    );
    assert_eq!(both("(list? (car (cdr `(a `(b)))))"), "ok #t");
}

#[test]
fn only_an_unquote_at_the_outer_level_is_evaluated() {
    assert_eq!(
        both("(define x 2) ``(f ,x ,,x)"),
        "ok (quasiquote (f (unquote x) (unquote 2)))"
    );
    assert_eq!(
        both("(define xs (list 1 2)) `(a `(b ,@xs) ,@xs)"),
        "ok (a (quasiquote (b (unquote-splice xs))) 1 2)"
    );
    assert_eq!(
        both("(define x 2) ```(,,,x ,,x)"),
        "ok (quasiquote (quasiquote ((unquote (unquote 2)) (unquote (unquote x)))))"
    );
}

#[test]
fn a_quote_inside_a_quasiquote_keeps_its_level() {
    assert_eq!(both("(define x 5) `(a ',x)"), "ok (a (quote 5))");
    assert_eq!(both("`(a 'b)"), "ok (a (quote b))");
}

#[test]
fn a_nested_template_evaluates_to_what_it_builds() {
    assert_eq!(
        both("(define x 2) (eval (car (cdr `(a `(b ,,x)))))"),
        "ok (b 2)"
    );
}

#[test]
fn a_macro_call_unquoted_at_the_outer_level_is_expanded() {
    assert_eq!(
        both("(defmacro twice (e) `(+ ,e ,e)) `(a `(b ,,(twice 1)))"),
        "ok (a (quasiquote (b (unquote 2))))"
    );
}

#[test]
fn a_macro_can_write_a_template() {
    assert_eq!(
        both(
            "(defmacro getter (i) `(lambda (xs) `(nth ,,i ,xs)))
             (eval ((getter 1) (quote (list 7 8))))"
        ),
        "ok 8"
    );
}
