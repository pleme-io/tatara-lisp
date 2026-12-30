use std::cmp::Ordering;

use tatara_lisp_eval::number::{float_as_int, int_against_float};
use tatara_lisp_eval::primitive::compare_values;
use tatara_lisp_eval::{install_full_stdlib_with, read_spanned, Interpreter, MapKey, Span, Value};

const EXACT: i64 = 1 << 53;

fn holds(src: &str) -> bool {
    let mut i: Interpreter<()> = Interpreter::new();
    install_full_stdlib_with(&mut i, &mut ());
    let forms = read_spanned(src).expect("reads");
    match i.eval_program(&forms, &mut ()) {
        Ok(Value::Bool(b)) => b,
        other => panic!("{src}: expected a Bool, got {other:?}"),
    }
}

fn ints() -> Vec<i64> {
    let mut out = vec![0, 1, -1, 2, -2, 3];
    for at in [
        EXACT,
        -EXACT,
        EXACT * 2,
        i64::MAX - 1025,
        i64::MIN + 1025,
        i64::MAX - 1,
        i64::MIN + 1,
    ] {
        out.extend([at - 1, at, at + 1]);
    }
    out
}

fn floats() -> Vec<f64> {
    let mut out = vec![
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.5,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::MIN,
    ];
    out.extend([f64::INFINITY, f64::NEG_INFINITY]);
    for i in ints() {
        let f = i as f64;
        out.extend([f, f.next_up(), f.next_down()]);
    }
    out
}

fn by_whole_numbers(i: i64, f: f64) -> Ordering {
    if f.is_infinite() || f.abs() >= 1e30 {
        return if f > 0.0 {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    let below = f.floor() as i128;
    match i128::from(i).cmp(&below) {
        Ordering::Equal if f > f.floor() => Ordering::Less,
        apart => apart,
    }
}

#[test]
fn an_int_and_a_float_compare_as_the_numbers_they_are() {
    for i in ints() {
        for f in floats() {
            assert_eq!(
                int_against_float(i, f),
                Some(by_whole_numbers(i, f)),
                "{i} against {f:?}"
            );
        }
        assert_eq!(int_against_float(i, f64::NAN), None);
    }
}

#[test]
fn a_float_is_an_int_only_when_it_is_that_number() {
    assert_eq!(float_as_int(4.0), Some(4));
    assert_eq!(float_as_int(-0.0), Some(0));
    assert_eq!(float_as_int(EXACT as f64), Some(EXACT));
    assert_eq!(float_as_int(-9_223_372_036_854_775_808.0), Some(i64::MIN));
    for f in [
        0.5,
        9_223_372_036_854_775_808.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert_eq!(float_as_int(f), None, "{f:?}");
    }
}

#[test]
fn every_operator_reads_the_same_order() {
    assert!(holds("(> 9007199254740993 9007199254740992.0)"));
    assert!(holds("(< 9007199254740992.0 9007199254740993)"));
    assert!(holds("(>= 9007199254740993 9007199254740992.0)"));
    assert!(!holds("(<= 9007199254740993 9007199254740992.0)"));
    assert!(!holds("(= 9007199254740993 9007199254740992.0)"));
    assert!(holds("(= 9007199254740992 9007199254740992.0)"));
    assert!(!holds("(>= 9223372036854775807 9223372036854775808.0)"));
    assert!(holds("(= 4 4.0)"));
    assert!(holds("(< 1 1.5 2)"));
}

#[test]
fn compare_and_the_map_order_agree_with_the_operators() {
    let sp = Span::synthetic();
    for i in ints() {
        for f in floats() {
            let want = by_whole_numbers(i, f);
            let (int, float) = (Value::Int(i), Value::Float(f));
            assert_eq!(compare_values(&int, &float, sp).unwrap(), want, "{i} {f:?}");
            assert_eq!(
                compare_values(&float, &int, sp).unwrap(),
                want.reverse(),
                "{f:?} {i}"
            );
            let keyed = MapKey::Int(i).cmp(&MapKey::Float(f.to_bits()));
            assert_eq!(keyed, want.then(Ordering::Less), "{i} {f:?}");
        }
    }
}
