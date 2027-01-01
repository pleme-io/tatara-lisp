//! A small list or map holds its own size in bytes, and the step past the few
//! keeps every value.
//!
//! Red run, recorded 2027-01-01 on v0.4.35: a list of three took 4.2 KB and a
//! map of three 3.5 KB, because each reserved a whole tree node.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use tatara_lisp_eval::persist::{List, Map, FEW_ENTRIES, FEW_ITEMS};
use tatara_lisp_eval::{MapKey, Value};

struct Counted;

thread_local! {
    static HELD: Cell<isize> = const { Cell::new(0) };
}

fn note(by: isize) {
    let _ = HELD.try_with(|h| h.set(h.get() + by));
}

unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note(l.size() as isize);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        note(-(l.size() as isize));
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ALLOCATOR: Counted = Counted;

fn bytes_of<T>(make: impl FnOnce() -> T) -> usize {
    let before = HELD.with(Cell::get);
    let held = make();
    let after = HELD.with(Cell::get);
    drop(held);
    (after - before) as usize
}

fn ints(n: usize) -> impl Iterator<Item = Value> {
    (0..n).map(|i| Value::Int(i as i64))
}

fn rows(n: usize) -> impl Iterator<Item = (MapKey, Value)> {
    (0..n).map(|i| (MapKey::Int(i as i64), Value::Int(i as i64)))
}

#[test]
fn few_items_hold_their_own_size() {
    let item = std::mem::size_of::<Value>();
    for n in 0..=FEW_ITEMS {
        assert_eq!(bytes_of(|| ints(n).collect::<List>()), n * item, "{n}");
    }
    let row = std::mem::size_of::<(MapKey, Value)>();
    for n in 0..=FEW_ENTRIES {
        assert_eq!(bytes_of(|| rows(n).collect::<Map>()), n * row, "{n}");
    }
}

fn shown(xs: &List) -> Vec<i64> {
    xs.iter()
        .map(|x| match x {
            Value::Int(n) => *n,
            other => panic!("not an int: {other:?}"),
        })
        .collect()
}

#[test]
fn a_list_keeps_its_items_across_the_step_past_few() {
    for n in [0, 1, FEW_ITEMS - 1, FEW_ITEMS, FEW_ITEMS + 1, 200] {
        let whole: Vec<i64> = (0..n as i64).collect();
        let xs: List = ints(n).collect();
        assert_eq!(shown(&xs), whole);
        assert_eq!(xs.len(), n);
        assert_eq!(xs.iter().len(), n);
        let back: Vec<i64> = whole.iter().rev().copied().collect();
        assert_eq!(shown(&xs.iter().rev().cloned().collect()), back);
        for cut in [0, 1, n / 2, n, n + 5] {
            let at = cut.min(n);
            assert_eq!(shown(&xs.take(cut)), whole[..at]);
            assert_eq!(shown(&xs.skip(cut)), whole[at..]);
            let mut joined = xs.take(cut);
            joined.append(xs.skip(cut));
            assert_eq!(shown(&joined), whole);
        }
        let mut grown = xs.clone();
        grown.push_back(Value::Int(-1));
        grown.push_front(Value::Int(-2));
        assert_eq!(shown(&grown), [&[-2], &whole[..], &[-1]].concat());
        assert_eq!(shown(&xs), whole);
        let mut more = xs.clone();
        more.extend(ints(n));
        assert_eq!(shown(&more), [&whole[..], &whole[..]].concat());
    }
}

#[test]
fn a_map_keeps_its_entries_across_the_step_past_few() {
    for n in [0, 1, FEW_ENTRIES, FEW_ENTRIES + 1, 100] {
        let mut m: Map = rows(n).collect();
        assert_eq!(m.len(), n);
        assert!(m.insert(MapKey::Int(-1), Value::Nil).is_none());
        let before = m.clone();
        assert!(matches!(
            m.insert(MapKey::Int(-1), Value::Int(7)),
            Some(Value::Nil)
        ));
        assert!(matches!(before.get(&MapKey::Int(-1)), Some(Value::Nil)));
        assert!(matches!(m.remove(&MapKey::Int(-1)), Some(Value::Int(7))));
        assert!(m.remove(&MapKey::Int(-1)).is_none());
        assert_eq!(m.len(), n);
        let keys: Vec<_> = m.sorted_iter().map(|(k, _)| k.clone()).collect();
        assert_eq!(keys, (0..n as i64).map(MapKey::Int).collect::<Vec<_>>());
        assert_eq!(m.into_iter().count(), n);
    }
}
