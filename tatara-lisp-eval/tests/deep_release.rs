use std::sync::Arc;

use tatara_lisp_eval::persist::{List, Map};
use tatara_lisp_eval::{MapKey, Value};

const DEEP: usize = 400_000;

fn on_a_small_stack(run: fn()) {
    let ran = std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(run)
        .expect("a thread")
        .join();
    assert!(ran.is_ok());
}

fn nested(mut wrap: impl FnMut(Value) -> Value) -> Value {
    (0..DEEP).fold(Value::Int(1), |held, _| wrap(held))
}

#[test]
fn a_deep_list_is_freed_on_a_small_stack() {
    on_a_small_stack(|| {
        drop(nested(|held| {
            Value::List(Arc::new(List::from_iter([Value::Int(0), held])))
        }));
    });
}

#[test]
fn a_deep_map_is_freed_on_a_small_stack() {
    on_a_small_stack(|| {
        drop(nested(|held| {
            let mut map = Map::new();
            map.insert(MapKey::Int(1), held);
            Value::Map(Arc::new(map))
        }));
    });
}

#[test]
fn every_value_of_a_deep_list_is_freed_once() {
    on_a_small_stack(|| {
        let leaf: Arc<str> = Arc::from("leaf");
        let held = leaf.clone();
        drop(nested(move |inner| {
            Value::List(Arc::new(List::from_iter([Value::Str(held.clone()), inner])))
        }));
        assert_eq!(Arc::strong_count(&leaf), 1);
    });
}
