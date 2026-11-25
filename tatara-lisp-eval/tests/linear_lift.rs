use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use tatara_lisp_eval::code::value_to_spanned;
use tatara_lisp_eval::{install_full_stdlib_with, read_spanned, Interpreter, Span, Value};

struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn counted<T>(work: impl FnOnce() -> T) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    let kept = work();
    let spent = ALLOCATIONS.with(Cell::get) - before;
    drop(kept);
    spent
}

fn chain(depth: usize) -> Value {
    (0..depth).fold(Value::Int(0), |inner, _| {
        Value::list(vec![Value::Symbol("f".into()), inner])
    })
}

fn lift_per_level(from: usize, to: usize) -> usize {
    let (short, long) = (chain(from), chain(to));
    let a = counted(|| value_to_spanned(&short, Span::synthetic()).expect("lifts"));
    let b = counted(|| value_to_spanned(&long, Span::synthetic()).expect("lifts"));
    (b - a) / (to - from)
}

fn nest(depth: usize, call: &str) -> String {
    (0..depth).fold("0".to_owned(), |inner, _| format!("({call} {inner})"))
}

fn allocations_running(src: &str) -> (usize, Value) {
    let mut i: Interpreter<()> = Interpreter::new();
    install_full_stdlib_with(&mut i, &mut ());
    let forms = read_spanned(src).expect("reads");
    let mut value = Value::Nil;
    let spent = counted(|| value = i.eval_program(&forms, &mut ()).expect("runs"));
    (spent, value)
}

fn nested_macro_calls(depth: usize) -> usize {
    let (spent, value) = allocations_running(&format!(
        "(defmacro inc (e) `(+ ,e 1)) {}",
        nest(depth, "inc")
    ));
    assert_eq!(format!("{value}"), depth.to_string());
    spent
}

fn eval_of_a_quoted_chain(depth: usize) -> usize {
    let (spent, value) = allocations_running(&format!(
        "(define (neg x) (- 0 x)) (eval (quote {}))",
        nest(depth, "neg")
    ));
    assert_eq!(format!("{value}"), "0");
    spent
}

#[test]
fn lifting_a_chain_of_one_argument_calls_costs_the_same_at_every_depth() {
    assert_eq!(lift_per_level(4, 8), lift_per_level(8, 12));
}

#[test]
fn a_deep_chain_lifts_back_to_the_form_it_was() {
    let lifted = value_to_spanned(&chain(16), Span::synthetic()).expect("lifts");
    assert_eq!(lifted.to_sexp().to_string(), nest(16, "f"));
}

#[test]
fn nested_macro_calls_expand_in_polynomial_work() {
    let (at_10, at_20) = (nested_macro_calls(10), nested_macro_calls(20));
    assert!(
        at_20 < at_10 * 8,
        "{at_10} allocations at depth 10 and {at_20} at depth 20"
    );
}

#[test]
fn eval_of_a_quoted_chain_lifts_in_linear_work() {
    let (at_10, at_20) = (eval_of_a_quoted_chain(10), eval_of_a_quoted_chain(20));
    assert!(
        at_20 < at_10 * 4,
        "{at_10} allocations at depth 10 and {at_20} at depth 20"
    );
}
