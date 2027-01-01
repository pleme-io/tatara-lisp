use std::any::Any;
use std::cell::{Cell, RefCell};

use crate::value::Value;

const NESTED: u32 = 64;

thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    static LATER: RefCell<Vec<Box<dyn Any>>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn nests(value: &Value) -> bool {
    !matches!(
        value,
        Value::Nil
            | Value::Bool(_)
            | Value::Int(_)
            | Value::Float(_)
            | Value::Str(_)
            | Value::Symbol(_)
            | Value::Keyword(_)
    )
}

pub(crate) fn release<T: 'static>(held: T) {
    let depth = DEPTH.try_with(Cell::get).unwrap_or(0);
    if depth >= NESTED {
        let mut held = Some(held);
        let _ = LATER.try_with(|later| {
            if let Some(held) = held.take() {
                later.borrow_mut().push(Box::new(held));
            }
        });
        return;
    }
    let _ = DEPTH.try_with(|d| d.set(depth + 1));
    drop(held);
    if depth == 0 {
        while let Ok(Some(next)) = LATER.try_with(|later| later.borrow_mut().pop()) {
            drop(next);
        }
    }
    let _ = DEPTH.try_with(|d| d.set(depth));
}
