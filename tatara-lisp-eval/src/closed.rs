use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, Weak};

use crate::env::{Env, Frame};
use crate::persist::{List, Map};
use crate::value::{Closure, ErrorObj, PromiseState, Value};
use crate::vm::run::CompiledClosure;

type Slot = Mutex<Value>;
type Host = Arc<dyn Any + Send + Sync>;
type At = *const ();

const DEPTH: usize = 64;

const FEW: usize = 16;

const FIRST_STEPS: usize = 32;

const STEPS: usize = 256;

const LAST_STEPS: usize = 4096;

const NEAR: usize = 2;

const MANY: usize = 64;

#[derive(Debug)]
pub struct ValueCell(Slot);

impl ValueCell {
    #[must_use]
    pub fn new(value: Value) -> Self {
        Self(Mutex::new(value))
    }

    #[must_use]
    pub fn get(&self) -> Value {
        self.0.lock().map_or(Value::Nil, |held| held.clone())
    }

    pub fn put(&self, value: Value) {
        let old = match self.0.lock() {
            Ok(mut held) => std::mem::replace(&mut *held, value),
            Err(_) => return,
        };
        drop(old);
    }
}

impl Drop for ValueCell {
    fn drop(&mut self) {
        if let Ok(held) = self.0.get_mut() {
            if crate::deep::nests(held) {
                crate::deep::release(std::mem::replace(held, Value::Nil));
            }
        }
    }
}

#[derive(Clone)]
enum Node {
    Scope(Arc<Frame>),
    Slot(Arc<Slot>),
    Closure(Arc<Closure>),
    List(Arc<List>),
    Map(Arc<Map>),
    Promise(Arc<Mutex<PromiseState>>),
    Error(Arc<ErrorObj>),
    Host(Host),
}

fn at<T: ?Sized>(arc: &Arc<T>) -> At {
    Arc::as_ptr(arc).cast::<()>()
}

impl Node {
    fn at(&self) -> At {
        match self {
            Self::Scope(a) => at(a),
            Self::Slot(a) => at(a),
            Self::Closure(a) => at(a),
            Self::List(a) => at(a),
            Self::Map(a) => at(a),
            Self::Promise(a) => at(a),
            Self::Error(a) => at(a),
            Self::Host(a) => at(a),
        }
    }

    fn strong(&self) -> usize {
        match self {
            Self::Scope(a) => Arc::strong_count(a),
            Self::Slot(a) => Arc::strong_count(a),
            Self::Closure(a) => Arc::strong_count(a),
            Self::List(a) => Arc::strong_count(a),
            Self::Map(a) => Arc::strong_count(a),
            Self::Promise(a) => Arc::strong_count(a),
            Self::Error(a) => Arc::strong_count(a),
            Self::Host(a) => Arc::strong_count(a),
        }
    }
}

struct Seen {
    at: At,
    node: Node,
    found: usize,
    out: (usize, usize),
}

type Held = [(At, usize)];

struct Walk<'a> {
    held: &'a Held,
    root: At,
    seen: Vec<Seen>,
    index: HashMap<At, usize>,
    edges: Vec<usize>,
    near: VecDeque<usize>,
    wide: VecDeque<usize>,
    searching: bool,
    steps: usize,
}

fn one_owner<T: ?Sized>(arc: &Arc<T>, depth: usize) -> bool {
    depth > 0 && Arc::strong_count(arc) == 1
}

impl<'a> Walk<'a> {
    fn closed(root: Node, held: &'a Held, limit: usize) -> bool {
        let mut walk = Walk {
            held,
            root: root.at(),
            seen: Vec::new(),
            index: HashMap::new(),
            edges: Vec::new(),
            near: VecDeque::new(),
            wide: VecDeque::new(),
            searching: false,
            steps: usize::MAX,
        };
        walk.note(root);
        walk.open(0);
        if walk.explained(0) {
            return true;
        }
        if limit == 0 {
            return false;
        }
        walk.steps = limit;
        walk.searching = true;
        for i in 1..walk.seen.len() {
            walk.queue(i);
        }
        while walk.steps > 0 {
            let Some(next) = walk.near.pop_front().or_else(|| walk.wide.pop_front()) else {
                break;
            };
            walk.open(next);
        }
        if walk.steps == 0 {
            walk.all_that_reach_the_root_are_explained()
        } else {
            !walk.root_is_live()
        }
    }

    fn all_that_reach_the_root_are_explained(&self) -> bool {
        let mut holders = vec![Vec::new(); self.seen.len()];
        for (i, seen) in self.seen.iter().enumerate() {
            for &reached in &self.edges[seen.out.0..seen.out.1] {
                holders[reached].push(i);
            }
        }
        let mut reaches = vec![false; self.seen.len()];
        reaches[0] = true;
        let mut todo = vec![0];
        while let Some(i) = todo.pop() {
            if !self.explained(i) {
                return false;
            }
            for &holder in &holders[i] {
                if !reaches[holder] {
                    reaches[holder] = true;
                    todo.push(holder);
                }
            }
        }
        true
    }

    fn explained(&self, i: usize) -> bool {
        let seen = &self.seen[i];
        let held: usize = self
            .held
            .iter()
            .filter(|(at, _)| *at == seen.at)
            .map(|(_, n)| n)
            .sum();
        seen.node.strong() == 1 + seen.found + held
    }

    fn root_is_live(&self) -> bool {
        let mut live: Vec<bool> = (0..self.seen.len()).map(|i| !self.explained(i)).collect();
        let mut todo: Vec<usize> = (0..live.len()).filter(|&i| live[i]).collect();
        while let Some(i) = todo.pop() {
            let (from, to) = self.seen[i].out;
            for &reached in &self.edges[from..to] {
                if !live[reached] {
                    live[reached] = true;
                    todo.push(reached);
                }
            }
        }
        live[0]
    }

    fn position(&self, at: At) -> Option<usize> {
        if self.seen.len() <= FEW {
            self.seen.iter().position(|s| s.at == at)
        } else {
            self.index.get(&at).copied()
        }
    }

    fn queue(&mut self, i: usize) {
        if matches!(self.seen[i].node, Node::List(_) | Node::Map(_)) {
            self.wide.push_back(i);
        } else {
            self.near.push_back(i);
        }
    }

    fn note(&mut self, node: Node) -> usize {
        let i = self.seen.len();
        self.seen.push(Seen {
            at: node.at(),
            node,
            found: 0,
            out: (0, 0),
        });
        if self.searching {
            self.queue(i);
        }
        if i == FEW {
            self.index = self
                .seen
                .iter()
                .enumerate()
                .map(|(i, s)| (s.at, i))
                .collect();
        } else if i > FEW {
            self.index.insert(self.seen[i].at, i);
        }
        i
    }

    fn see(&mut self, at: At, node: impl FnOnce() -> Node) {
        let i = match self.position(at) {
            Some(i) => i,
            None => self.note(node()),
        };
        self.seen[i].found += 1;
        self.edges.push(i);
    }

    fn open(&mut self, i: usize) {
        let from = self.edges.len();
        let node = self.seen[i].node.clone();
        match &node {
            Node::Scope(frame) => frame.each(|v| self.value(v, DEPTH)),
            Node::Slot(slot) => self.slot(slot, DEPTH),
            Node::Closure(c) => self.env(&c.captured_env),
            Node::List(l) => self.list(l, DEPTH),
            Node::Map(m) => self.map(m, DEPTH),
            Node::Promise(p) => self.promise(p, DEPTH),
            Node::Error(e) => self.error(e, DEPTH),
            Node::Host(any) => self.host(any.as_ref(), DEPTH),
        }
        self.seen[i].out = (from, self.edges.len());
    }

    fn value(&mut self, v: &Value, depth: usize) {
        if self.steps == 0 {
            return;
        }
        self.steps -= 1;
        #[cfg(test)]
        tests::VISITED.set(tests::VISITED.get() + 1);
        let next = depth.saturating_sub(1);
        match v {
            Value::Closure(c) => self.closure(c, depth),
            Value::List(l) if one_owner(l, depth) => self.list(l, next),
            Value::List(l) => self.see(at(l), || Node::List(l.clone())),
            Value::Map(m) if one_owner(m, depth) => self.map(m, next),
            Value::Map(m) => self.see(at(m), || Node::Map(m.clone())),
            Value::Promise(p) if one_owner(p, depth) => self.promise(p, next),
            Value::Promise(p) => self.see(at(p), || Node::Promise(p.clone())),
            Value::Error(e) if one_owner(e, depth) => self.error(e, next),
            Value::Error(e) => self.see(at(e), || Node::Error(e.clone())),
            Value::Foreign(any) if !(any.is::<CompiledClosure>() || any.is::<ValueCell>()) => {}
            Value::Foreign(any) if one_owner(any, depth) => self.host(any.as_ref(), next),
            Value::Foreign(any) => self.see(at(any), || Node::Host(any.clone())),
            Value::Nil
            | Value::Bool(_)
            | Value::Int(_)
            | Value::Float(_)
            | Value::Str(_)
            | Value::Symbol(_)
            | Value::Keyword(_)
            | Value::NativeFn(_)
            | Value::Sexp(..) => {}
        }
    }

    fn closure(&mut self, c: &Arc<Closure>, depth: usize) {
        if one_owner(c, depth) {
            self.env(&c.captured_env);
        } else {
            self.see(at(c), || Node::Closure(c.clone()));
        }
    }

    fn env(&mut self, env: &Env) {
        for frame in env.frames() {
            if at(frame) == self.root || frame.is_ended_scope() {
                self.see(at(frame), || Node::Scope(frame.clone()));
            }
        }
    }

    fn list(&mut self, list: &List, depth: usize) {
        if list.sole() {
            for v in list {
                self.value(v, depth);
            }
        }
    }

    fn map(&mut self, map: &Map, depth: usize) {
        if map.sole() {
            for v in map.values() {
                self.value(v, depth);
            }
        }
    }

    fn promise(&mut self, promise: &Mutex<PromiseState>, depth: usize) {
        if let Ok(state) = promise.try_lock() {
            match &*state {
                PromiseState::Pending(thunk) => self.closure(thunk, depth),
                PromiseState::Forced(v) => self.value(v, depth),
            }
        }
    }

    fn error(&mut self, error: &ErrorObj, depth: usize) {
        for (k, v) in &error.data {
            self.value(k, depth);
            self.value(v, depth);
        }
    }

    fn slot(&mut self, slot: &Slot, depth: usize) {
        if let Ok(held) = slot.try_lock() {
            self.value(&held, depth);
        }
    }

    fn host(&mut self, any: &(dyn Any + Send + Sync), depth: usize) {
        if let Some(cell) = any.downcast_ref::<ValueCell>() {
            self.slot(&cell.0, depth);
        } else if let Some(cc) = any.downcast_ref::<CompiledClosure>() {
            self.env(&cc.globals);
            for captured in &cc.captures {
                if one_owner(captured, depth) {
                    self.slot(captured, depth.saturating_sub(1));
                } else {
                    self.see(at(captured), || Node::Slot(captured.clone()));
                }
            }
        }
    }
}

fn release_frame(frame: &Arc<Frame>, held: &Held, limit: usize) -> bool {
    Walk::closed(Node::Scope(frame.clone()), held, limit) && frame.drain()
}

fn release_slot(slot: &Arc<Slot>, held: &Held, limit: usize) -> bool {
    if !Walk::closed(Node::Slot(slot.clone()), held, limit) {
        return false;
    }
    let old = match slot.lock() {
        Ok(mut held) => std::mem::replace(&mut *held, Value::Nil),
        Err(_) => return false,
    };
    drop(old);
    true
}

fn holds(frames: &[Arc<Frame>]) -> Vec<(At, usize)> {
    frames.iter().map(|f| (at(f), 1)).collect()
}

pub(crate) fn release_scope(frame: &Arc<Frame>) -> bool {
    if Arc::strong_count(frame) == 1 {
        return frame.drain();
    }
    release_frame(frame, &[(at(frame), 1)], 0)
}

pub(crate) fn end_scopes(ending: &[Arc<Frame>]) -> usize {
    let mut released = 0;
    for frame in ending.iter().rev() {
        frame.end_scope();
        let freed = if Arc::strong_count(frame) == 1 {
            frame.drain()
        } else {
            release_frame(frame, &holds(ending), 0)
        };
        if freed {
            released += 1;
        } else {
            keep(Ended::Scope(Arc::downgrade(frame)));
        }
    }
    released
}

pub(crate) fn release_program(own: &[Arc<Frame>]) -> usize {
    own.iter()
        .filter(|frame| release_frame(frame, &holds(own), usize::MAX))
        .count()
}

pub(crate) fn end_slots<'a>(slots: impl Iterator<Item = &'a Arc<Slot>> + Clone) {
    for slot in slots.clone() {
        if Arc::strong_count(slot) == 1 || !holds_more(slot) {
            continue;
        }
        let held: Vec<(At, usize)> = slots.clone().map(|s| (at(s), 1)).collect();
        if !release_slot(slot, &held, 0) {
            keep(Ended::Slot(Arc::downgrade(slot)));
        }
    }
}

fn holds_more(slot: &Slot) -> bool {
    slot.try_lock().is_ok_and(|held| {
        matches!(
            &*held,
            Value::Closure(_)
                | Value::Foreign(_)
                | Value::List(_)
                | Value::Map(_)
                | Value::Promise(_)
                | Value::Error(_)
        )
    })
}

enum Ended {
    Scope(Weak<Frame>),
    Slot(Weak<Slot>),
}

impl Ended {
    fn look(&self, limit: usize) -> Option<bool> {
        match self {
            Self::Scope(weak) => {
                let frame = weak.upgrade()?;
                Some(release_frame(&frame, &[(at(&frame), 1)], limit))
            }
            Self::Slot(weak) => {
                let slot = weak.upgrade()?;
                Some(release_slot(&slot, &[(at(&slot), 1)], limit))
            }
        }
    }
}

struct Entry {
    n: u64,
    steps: usize,
    ended: Ended,
}

thread_local! {
    static NEXT: Cell<u64> = const { Cell::new(1) };
    static LAST: Cell<u64> = const { Cell::new(0) };
    static LOOK_AT: Cell<usize> = const { Cell::new(MANY) };
    static ENDED: RefCell<Vec<Entry>> = const { RefCell::new(Vec::new()) };
}

fn keep(ended: Ended) {
    let n = NEXT.get();
    let kept = ENDED.try_with(|list| {
        list.borrow_mut().push(Entry {
            n,
            steps: FIRST_STEPS,
            ended,
        });
    });
    if kept.is_ok() {
        NEXT.set(n + 1);
        LAST.set(n);
    }
}

#[inline]
pub(crate) fn mark() -> u64 {
    NEXT.get()
}

#[inline]
pub(crate) fn settle(from: u64) {
    if LAST.get() < from {
        return;
    }
    while look(from, NEAR, 0) && LAST.get() >= from {}
    settle_many();
}

#[inline]
pub(crate) fn settle_many() {
    if LAST.get() == 0 {
        return;
    }
    let length = || ENDED.try_with(|list| list.borrow().len()).unwrap_or(0);
    if length() >= LOOK_AT.get() {
        look(0, usize::MAX, 0);
        LOOK_AT.set(MANY.max(2 * length()));
    }
}

pub(crate) fn settle_all(from: u64) {
    if LAST.get() >= from {
        look(from, usize::MAX, LAST_STEPS);
    }
}

fn look(from: u64, most: usize, least: usize) -> bool {
    let taken = ENDED.try_with(|list| {
        let mut list = list.borrow_mut();
        let first = list.partition_point(|e| e.n < from);
        let start = first.max(list.len().saturating_sub(most));
        list.split_off(start)
    });
    let Ok(mut taken) = taken else {
        return false;
    };
    for _ in 0..2 {
        let mut freed = false;
        let mut left = Vec::new();
        while let Some(mut entry) = taken.pop() {
            match entry.ended.look(entry.steps.max(least)) {
                Some(true) => freed = true,
                Some(false) => {
                    entry.steps = STEPS.min(2 * entry.steps);
                    left.push(entry);
                }
                None => {}
            }
        }
        left.reverse();
        taken = left;
        if !freed || taken.is_empty() {
            break;
        }
    }
    let none_left = taken.is_empty();
    let put_back = ENDED.try_with(|list| {
        let mut list = list.borrow_mut();
        if let Some(first) = taken.first().map(|e| e.n) {
            let start = list.partition_point(|e| e.n < first);
            drop(list.splice(start..start, taken));
        }
        LAST.set(list.last().map_or(0, |e| e.n));
    });
    none_left && put_back.is_ok()
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use crate::{install_full_stdlib_with, read_spanned, Interpreter};

    thread_local! {
        pub(super) static VISITED: Cell<usize> = const { Cell::new(0) };
    }

    fn visited(vm: bool, define: &str, ask: &str) -> usize {
        let mut program: Interpreter<()> = Interpreter::new();
        install_full_stdlib_with(&mut program, &mut ());
        let mut run = |src: &str| {
            let forms = read_spanned(src).expect("reads");
            let ran = if vm {
                program.eval_program_vm(&forms, &mut ())
            } else {
                program.eval_program(&forms, &mut ())
            };
            ran.expect("runs");
        };
        run(define);
        let before = VISITED.get();
        run(ask);
        VISITED.get() - before
    }

    #[test]
    fn a_call_does_not_pay_for_a_large_value_it_was_given() {
        for vm in [false, true] {
            let steps = visited(
                vm,
                "(define rows (map (lambda (i) (list i i)) (range 0 2000))) \
                 (define (f r) (define own (lambda (y) (length r))) (own 1)) \
                 (define (go-on n) (if (= n 0) 0 (begin (f rows) (go-on (- n 1)))))",
                "(go-on 1000)",
            );
            assert!(
                steps <= 1000 * 16,
                "vm {vm}: {steps} values read for 1000 calls"
            );
        }
    }

    #[test]
    fn functions_that_live_on_cost_a_bounded_look_each() {
        let count = || {
            [false, true].map(|vm| {
                visited(
                    vm,
                    "(define (go-on n f) \
                       (if (= n 0) 0 (go-on (- n 1) (lambda (x) (+ 1 (f x))))))",
                    "(go-on 4000 (lambda (x) x))",
                )
            })
        };
        let steps = std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(count)
            .expect("a thread")
            .join()
            .expect("runs");
        assert!(
            steps.iter().all(|n| *n <= 4000 * 200),
            "walker, vm: {steps:?} values read for 4000 functions"
        );
    }
}
