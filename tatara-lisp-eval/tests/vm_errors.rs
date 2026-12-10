use tatara_lisp_eval::{
    install_full_stdlib_with, read_spanned, Arity, EvalError, Interpreter, Value,
};

fn fresh() -> Interpreter<()> {
    let mut i: Interpreter<()> = Interpreter::new();
    install_full_stdlib_with(&mut i, &mut ());
    i
}

fn walker(src: &str) -> Result<Value, EvalError> {
    fresh().eval_program(&read_spanned(src).expect("reads"), &mut ())
}

fn vm(src: &str) -> Result<Value, EvalError> {
    fresh().eval_program_vm(&read_spanned(src).expect("reads"), &mut ())
}

fn arity(e: EvalError) -> (Arity, usize) {
    match e {
        EvalError::ArityMismatch { expected, got, .. } => (expected, got),
        other => panic!("not an arity error: {other:?}"),
    }
}

#[test]
fn a_call_through_a_value_with_too_few_arguments_is_an_arity_error_on_both_executors() {
    let src = "(define (f a b) a) (define g f) (g 1)";
    let w = arity(walker(src).unwrap_err());
    let v = arity(vm(src).unwrap_err());
    assert_eq!(v, (Arity::Exact(2), 1));
    assert_eq!(w.1, v.1);
}

#[test]
fn a_rest_function_short_of_its_required_arguments_wants_at_least_them_on_the_vm() {
    let src = "(define (pack a b &rest r) r) (define g pack) (g 1)";
    assert_eq!(arity(vm(src).unwrap_err()), (Arity::AtLeast(2), 1));
    assert!(vm("(define (pack a b &rest r) r) (define g pack) (g 1 2 3)").is_ok());
}

#[test]
fn an_unbound_name_on_the_vm_is_an_unbound_symbol_at_its_place() {
    let e = vm("(define (f) (nope)) (f)").unwrap_err();
    match e {
        EvalError::UnboundSymbol { name, at } => {
            assert_eq!(&*name, "nope");
            assert!(at.end > at.start);
        }
        other => panic!("not unbound: {other:?}"),
    }
    assert!(matches!(
        walker("(define (f) (nope)) (f)").unwrap_err(),
        EvalError::UnboundSymbol { .. }
    ));
}
