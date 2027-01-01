use tatara_lisp_eval::{install_full_stdlib_with, read_spanned, Interpreter, Value};

fn answers(src: &str) -> [Value; 2] {
    let run = |vm: bool| {
        let mut i: Interpreter<()> = Interpreter::new();
        install_full_stdlib_with(&mut i, &mut ());
        let forms = read_spanned(src).expect("reads");
        if vm {
            i.eval_program_vm(&forms, &mut ())
        } else {
            i.eval_program(&forms, &mut ())
        }
        .unwrap_or_else(|e| panic!("{src}: {e:?}"))
    };
    [run(false), run(true)]
}

fn float(src: &str, want: f64) {
    for got in answers(src) {
        match got {
            Value::Float(n) => assert_eq!(n.to_bits(), want.to_bits(), "{src}: {n}"),
            other => panic!("{src}: expected a Float, got {other:?}"),
        }
    }
}

fn int(src: &str, want: i64) {
    for got in answers(src) {
        match got {
            Value::Int(n) => assert_eq!(n, want, "{src}"),
            other => panic!("{src}: expected an Int, got {other:?}"),
        }
    }
}

#[test]
fn the_least_and_the_most_are_always_one_of_the_arguments() {
    float("(min 1.0e19 1.0e20)", 1.0e19);
    float("(max -1.0e19 -1.0e20)", -1.0e19);
    float("(min 1.0e19)", 1.0e19);
    float("(max -1.0e300)", -1.0e300);
    float("(min 1 2.5)", 1.0);
    float("(max 1 2.5)", 2.5);
    int("(min 4 2 8)", 2);
    int("(max 1 5 3)", 5);
}

#[test]
fn a_sum_keeps_the_sign_of_zero() {
    float("(+ -0.0 -0.0)", -0.0);
    float("(+ -0.0)", -0.0);
    float("(+ -0.0 0.0)", 0.0);
    float("(* 1.0 -0.0)", -0.0);
    float("(* -0.0)", -0.0);
}

#[test]
fn a_fold_of_nothing_is_the_number_that_changes_nothing() {
    int("(+)", 0);
    int("(*)", 1);
}

#[test]
fn an_integer_fold_still_refuses_what_does_not_fit() {
    for src in [
        "(+ 9223372036854775807 1)",
        "(* 9223372036854775807 2)",
        "(+ 1.0 9223372036854775807 1)",
    ] {
        let mut i: Interpreter<()> = Interpreter::new();
        install_full_stdlib_with(&mut i, &mut ());
        let forms = read_spanned(src).expect("reads");
        let held = i.eval_program(&forms, &mut ()).is_err();
        assert_eq!(held, !src.contains('.'), "{src}");
    }
}

#[test]
fn an_exact_zero_has_no_sign_so_taking_from_it_flips_the_sign() {
    float("(- 0 0.0)", -0.0);
    float("(- 0 (- 0 0.0))", 0.0);
    float("(- 0 2.5)", -2.5);
    float("(- 0.0 0.0)", 0.0);
    float("(- 3 3.0)", 0.0);
    int("(- 0 7)", -7);
}
