use std::cmp::Ordering;
use std::sync::Arc;

use tatara_lisp_eval::{install_full_stdlib_with, Interpreter, MapKey, Value};

fn keys_of_every_kind() -> Vec<MapKey> {
    vec![
        MapKey::Nil,
        MapKey::Bool(false),
        MapKey::Bool(true),
        MapKey::Int(i64::MIN),
        MapKey::Float(f64::NEG_INFINITY.to_bits()),
        MapKey::Int(-1),
        MapKey::Float((-0.5f64).to_bits()),
        MapKey::Int(0),
        MapKey::Float(0.0f64.to_bits()),
        MapKey::Float((-0.0f64).to_bits()),
        MapKey::Int(1),
        MapKey::Float(1.0f64.to_bits()),
        MapKey::Float(1.5f64.to_bits()),
        MapKey::Int(9_007_199_254_740_992),
        MapKey::Int(9_007_199_254_740_993),
        MapKey::Float(9_007_199_254_740_992.0f64.to_bits()),
        MapKey::Int(10),
        MapKey::Int(9),
        MapKey::Int(i64::MAX),
        MapKey::Float(f64::INFINITY.to_bits()),
        MapKey::Float(f64::NAN.to_bits()),
        MapKey::Float(f64::NAN.to_bits() | 1),
        MapKey::Str(Arc::from("")),
        MapKey::Str(Arc::from("a")),
        MapKey::Str(Arc::from("a1")),
        MapKey::Str(Arc::from("b")),
        MapKey::Symbol(Arc::from("a")),
        MapKey::Symbol(Arc::from("b")),
        MapKey::Keyword(Arc::from("a")),
        MapKey::Keyword(Arc::from("a!")),
        MapKey::Keyword(Arc::from("b")),
    ]
}

#[test]
fn map_keys_have_one_total_order_that_agrees_with_equality() {
    let keys = keys_of_every_kind();
    for a in &keys {
        for b in &keys {
            assert_eq!(a.cmp(b) == Ordering::Equal, a == b, "{a:?} against {b:?}");
            assert_eq!(a.cmp(b), b.cmp(a).reverse(), "{a:?} against {b:?}");
            for c in &keys {
                if a < b && b < c {
                    assert!(a < c, "{a:?} < {b:?} < {c:?}");
                }
            }
        }
    }
}

#[test]
fn the_order_is_nil_bools_numbers_strings_symbols_keywords() {
    let mut keys = keys_of_every_kind();
    keys.reverse();
    keys.sort();
    let shown: Vec<String> = keys.iter().map(|k| format!("{k:?}")).collect();
    assert_eq!(
        shown,
        [
            "Nil",
            "Bool(false)",
            "Bool(true)",
            &format!("Float({})", f64::NEG_INFINITY.to_bits()),
            "Int(-9223372036854775808)",
            "Int(-1)",
            &format!("Float({})", (-0.5f64).to_bits()),
            "Int(0)",
            &format!("Float({})", 0.0f64.to_bits()),
            &format!("Float({})", (-0.0f64).to_bits()),
            "Int(1)",
            &format!("Float({})", 1.0f64.to_bits()),
            &format!("Float({})", 1.5f64.to_bits()),
            "Int(9)",
            "Int(10)",
            "Int(9007199254740992)",
            "Int(9007199254740993)",
            &format!("Float({})", 9_007_199_254_740_992.0f64.to_bits()),
            "Int(9223372036854775807)",
            &format!("Float({})", f64::INFINITY.to_bits()),
            &format!("Float({})", f64::NAN.to_bits()),
            &format!("Float({})", f64::NAN.to_bits() | 1),
            "Str(\"\")",
            "Str(\"a\")",
            "Str(\"a1\")",
            "Str(\"b\")",
            "Symbol(\"a\")",
            "Symbol(\"b\")",
            "Keyword(\"a\")",
            "Keyword(\"a!\")",
            "Keyword(\"b\")",
        ]
    );
}

fn built(order: &[usize]) -> Value {
    let entries = [
        (MapKey::Keyword(Arc::from("e")), Value::Int(5)),
        (MapKey::Keyword(Arc::from("a")), Value::Int(1)),
        (MapKey::Str(Arc::from("s")), Value::Str(Arc::from("t"))),
        (MapKey::Int(10), Value::Int(10)),
        (MapKey::Int(9), Value::Int(9)),
        (MapKey::Nil, Value::Nil),
        (
            MapKey::Keyword(Arc::from("m")),
            Value::map([
                (MapKey::Keyword(Arc::from("y")), Value::Int(2)),
                (MapKey::Keyword(Arc::from("x")), Value::Int(1)),
                (MapKey::Keyword(Arc::from("z")), Value::Int(3)),
            ]),
        ),
        (MapKey::Bool(true), Value::Bool(true)),
    ];
    Value::map(order.iter().map(|&i| entries[i].clone()))
}

#[test]
fn equal_maps_display_as_one_text_however_they_were_built() {
    let texts: std::collections::BTreeSet<String> = (0..64)
        .map(|r| {
            let order: Vec<usize> = (0..8).map(|i| (i * 3 + r) % 8).collect();
            format!("{}", built(&order))
        })
        .collect();
    assert_eq!(
        texts.into_iter().collect::<Vec<_>>(),
        ["{() (), #t #t, 9 9, 10 10, \"s\" \"t\", :a 1, :e 5, :m {:x 1, :y 2, :z 3}}"]
    );
}

#[test]
fn the_printers_write_a_map_in_the_key_order() {
    let mut interp: Interpreter<()> = Interpreter::new();
    let mut host = ();
    install_full_stdlib_with(&mut interp, &mut host);
    let texts: std::collections::BTreeSet<String> = (0..64)
        .map(|i| {
            let src = format!("(string (hash-map :d 4 :b 2 :e {i} :a 1 :c 3))");
            let forms = tatara_lisp_eval::read_spanned(&src).expect("parse");
            match interp.eval_program(&forms, &mut host) {
                Ok(Value::Str(s)) => s.replace(&format!(":e {i}"), ":e _"),
                other => panic!("{src}: {other:?}"),
            }
        })
        .collect();
    assert_eq!(
        texts.into_iter().collect::<Vec<_>>(),
        ["{:a 1, :b 2, :c 3, :d 4, :e _}"]
    );
}
