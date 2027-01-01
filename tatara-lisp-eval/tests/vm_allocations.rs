use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use tatara_lisp_eval::{install_full_stdlib_with, read_spanned, Interpreter};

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

fn allocations_running(src: &str) -> usize {
    let mut i: Interpreter<()> = Interpreter::new();
    install_full_stdlib_with(&mut i, &mut ());
    let forms = read_spanned(src).expect("reads");
    let before = ALLOCATIONS.with(Cell::get);
    i.eval_program_vm(&forms, &mut ()).expect("runs");
    ALLOCATIONS.with(Cell::get) - before
}

fn per_step(steps: usize, program: impl Fn(usize) -> String) -> usize {
    let small = allocations_running(&program(10));
    let large = allocations_running(&program(10 + steps));
    large.saturating_sub(small) / steps
}

#[test]
fn a_counted_loop_on_the_vm_allocates_nothing_per_step() {
    let steps = per_step(20_000, |n| {
        format!(
            "(define (down n acc) (if (= n 0) acc (down (- n 1) (+ acc (* 2 n))))) (down {n} 0)"
        )
    });
    assert_eq!(steps, 0);
}

#[test]
fn a_non_tail_recursive_call_allocates_nothing_per_call() {
    let steps = per_step(2_000, |n| {
        format!("(define (depth n) (if (< n 1) 0 (+ 1 (depth (- n 1))))) (depth {n})")
    });
    assert_eq!(steps, 0);
}

#[test]
fn an_operator_on_the_stack_floor_runs_in_place() {
    let in_place = allocations_running("(< 1.5 2.5)");
    let called = allocations_running("(< 1 2.5)");
    assert!(in_place < called, "in place {in_place}, called {called}");
    let same = allocations_running("(+ 1.5 2.5)");
    let mixed = allocations_running("(+ 1 2.5)");
    assert_eq!(mixed, same, "an integer meets a float in place");
}

fn allocations_compiling(src: &str) -> (usize, tatara_lisp_eval::vm::Chunk) {
    let forms = read_spanned(src).expect("reads");
    let before = ALLOCATIONS.with(Cell::get);
    let chunk = tatara_lisp_eval::vm::compile_program(&forms).expect("compiles");
    (ALLOCATIONS.with(Cell::get) - before, chunk)
}

#[test]
fn a_named_definition_compiles_with_no_more_allocation_than_its_lambda() {
    let body: String = (0..200)
        .map(|i| format!("(if (> x {i}) (list x {i} \"s{i}\") (+ x {i}))"))
        .collect::<Vec<_>>()
        .join(" ");
    let (named, named_chunk) = allocations_compiling(&format!("(define (f x) {body})"));
    let (lambda, lambda_chunk) = allocations_compiling(&format!("(define f (lambda (x) {body}))"));
    assert!(
        named <= lambda + 1,
        "(define (f x) ...) allocated {named} times, (define f (lambda (x) ...)) {lambda}, and only its name more"
    );
    assert_eq!(named_chunk.fn_table.len(), lambda_chunk.fn_table.len());
    for (a, b) in named_chunk.fn_table.iter().zip(&lambda_chunk.fn_table) {
        assert_eq!(a.params, b.params);
        assert_eq!(a.ops, b.ops);
        assert_eq!(a.locals, b.locals);
        let tree =
            |body: &[tatara_lisp::Spanned]| body.iter().map(|f| f.to_sexp()).collect::<Vec<_>>();
        assert_eq!(tree(&a.source_body), tree(&b.source_body));
    }
}
