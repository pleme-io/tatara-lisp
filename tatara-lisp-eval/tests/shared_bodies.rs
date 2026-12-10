use std::sync::Arc;

use tatara_lisp_eval::vm::{compile_program, Vm};
use tatara_lisp_eval::{read_spanned, Interpreter};

#[test]
fn a_run_and_its_closures_share_the_compiled_bodies_of_the_chunk() {
    let mut interp: Interpreter<()> = Interpreter::new();
    let forms = read_spanned("(define (f x) x) (f 1)").expect("parse");
    let expanded = interp.expand_program(&forms, &mut ()).expect("expand");
    let chunk = compile_program(&expanded).expect("compile");
    assert_eq!(Arc::strong_count(&chunk.top), 1);
    assert_eq!(Arc::strong_count(&chunk.fn_table[0]), 1);
    let mut vm = Vm::new();
    vm.run(&chunk, &mut interp, &mut ()).expect("runs");
    assert_eq!(
        Arc::strong_count(&chunk.fn_table[0]),
        3,
        "the chunk, the run's chunk and the closure f hold one body"
    );
}
