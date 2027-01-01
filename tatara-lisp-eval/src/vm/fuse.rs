//! Groups of instructions the VM runs as one.
//!
//! [`fuse`] reads a compiled function and answers, for every instruction, the
//! longest group that starts there. The instructions stay as they are: a group
//! is a second reading of them, so a jump into the middle of one, a budget that
//! ends inside one and a parked frame all still name a plain instruction.
//!
//! A group computes only from locals and literals through adopted operators, so
//! nothing it does can be seen until it ends. One that meets a value it cannot
//! carry, or an operation that does not fit, has changed nothing, and the
//! plain instructions run in its place and raise what they always raised.

use super::chunk::{Chunk, CompiledFn};
use super::op::{Arith, Op};
use super::run::CompiledClosure;
use crate::value::Value;

pub(crate) const MOST_ARGS: usize = 6;

pub(crate) const MOST_HELD: usize = 8;

const FAR: usize = 256;

/// Push what `make` gives with the room made first, so it is written where it
/// stays. `Vec::push` takes a finished value and may have to grow, so that value
/// is built beside the vector and copied in: its fields are written one by one
/// and read back as blocks, which stalls the processor on every push.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn push<T>(to: &mut Vec<T>, make: impl FnOnce() -> T) {
    to.extend(std::iter::once_with(make));
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    I,
    F,
    B,
}

/// An integer, a float or a boolean as its kind and its bits, so that one
/// travels in two registers. An enum over the three is passed in memory, where
/// its kind and its payload are written apart and read back as one, and the
/// processor waits for both writes every time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Num {
    pub(crate) kind: Kind,
    bits: u64,
}

impl Num {
    #[inline]
    pub(crate) const fn int(n: i64) -> Self {
        Self {
            kind: Kind::I,
            bits: n.cast_unsigned(),
        }
    }

    #[inline]
    pub(crate) const fn float(x: f64) -> Self {
        Self {
            kind: Kind::F,
            bits: x.to_bits(),
        }
    }

    #[inline]
    pub(crate) const fn truth(b: bool) -> Self {
        Self {
            kind: Kind::B,
            bits: b as u64,
        }
    }

    #[inline]
    pub(crate) const fn as_int(self) -> i64 {
        self.bits.cast_signed()
    }

    #[inline]
    pub(crate) const fn as_float(self) -> f64 {
        f64::from_bits(self.bits)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn of(v: &Value) -> Option<Self> {
        match v {
            Value::Int(n) => Some(Self::int(*n)),
            Value::Float(x) => Some(Self::float(*x)),
            Value::Bool(b) => Some(Self::truth(*b)),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn value(self) -> Value {
        match self.kind {
            Kind::I => Value::Int(self.as_int()),
            Kind::F => Value::Float(self.as_float()),
            Kind::B => Value::Bool(self.bits != 0),
        }
    }

    /// Push this, each kind by its own write, so the value is made where it
    /// stays and never copied there.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn push_on(self, stack: &mut Vec<Value>) {
        match self.kind {
            Kind::I => push(stack, || Value::Int(self.as_int())),
            Kind::F => push(stack, || Value::Float(self.as_float())),
            Kind::B => push(stack, || Value::Bool(self.bits != 0)),
        }
    }

    /// Put this in `slot`, as [`Self::push_on`] pushes it.
    #[inline]
    pub(crate) fn put(self, slot: &mut Value) {
        match (self.kind, &mut *slot) {
            (Kind::I, Value::Int(n)) => *n = self.as_int(),
            (Kind::F, Value::Float(x)) => *x = self.as_float(),
            (Kind::I, _) => *slot = Value::Int(self.as_int()),
            (Kind::F, _) => *slot = Value::Float(self.as_float()),
            (Kind::B, _) => *slot = Value::Bool(self.bits != 0),
        }
    }

    #[inline]
    pub(crate) const fn truthy(self) -> bool {
        !matches!(self.kind, Kind::B) || self.bits != 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Leaf {
    Local(u32),
    Captured(u32),
    Just(Num),
}

/// Where a call finds the function it calls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Callee {
    Global(u32),
    Local(u32),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Step {
    Take(Leaf),
    Apply(Arith),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Expr {
    One(Leaf),
    Two(Arith, Leaf, Leaf),
    Many { from: u32, to: u32 },
}

/// An [`Expr`] with the operators it needs, one bit for each [`Arith`], and how
/// many instructions it stands for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Sum {
    pub(crate) expr: Expr,
    pub(crate) needs: u16,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Group {
    Plain,
    Hold(Arith),
    Push(Sum),
    Unless {
        test: Sum,
        otherwise: u32,
    },
    Answer(Sum),
    Invoke {
        callee: Callee,
        args: u32,
        count: u8,
        needs: u16,
        tail: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Entry {
    pub(crate) group: Group,
    pub(crate) spans: u32,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Fused {
    pub(crate) at: Box<[Entry]>,
    pub(crate) steps: Box<[Step]>,
    pub(crate) args: Box<[Expr]>,
}

#[derive(Default)]
struct Build {
    steps: Vec<Step>,
    args: Vec<Expr>,
}

struct Read {
    steps: Vec<Step>,
    needs: u16,
    next: usize,
}

pub(crate) const fn bit(kind: Arith) -> u16 {
    1 << kind as u16
}

fn leaf(op: &Op, chunk: &Chunk) -> Option<Leaf> {
    Some(match op {
        Op::LoadLocal(i) => Leaf::Local(u32::try_from(*i).ok()?),
        Op::LoadCaptured(i) => Leaf::Captured(u32::try_from(*i).ok()?),
        Op::Int(n) => Leaf::Just(Num::int(*n)),
        Op::True => Leaf::Just(Num::truth(true)),
        Op::False => Leaf::Just(Num::truth(false)),
        Op::Const(i) => Leaf::Just(Num::of(chunk.consts.values.get(*i)?)?),
        _ => return None,
    })
}

fn operator(op: &Op, chunk: &Chunk) -> Option<Arith> {
    match op {
        Op::LoadGlobal(i) => Arith::of(chunk.names.names.get(*i)?),
        _ => None,
    }
}

fn expression(ops: &[Op], chunk: &Chunk, at: usize, held: usize) -> Option<Read> {
    let op = ops.get(at)?;
    if held > MOST_HELD {
        return None;
    }
    if let Some(one) = leaf(op, chunk) {
        return Some(Read {
            steps: vec![Step::Take(one)],
            needs: 0,
            next: at + 1,
        });
    }
    let kind = operator(op, chunk)?;
    let left = expression(ops, chunk, at + 1, held)?;
    let right = expression(ops, chunk, left.next, held + 1)?;
    if ops.get(right.next) != Some(&Op::Arith(kind)) {
        return None;
    }
    let mut steps = left.steps;
    steps.extend(right.steps);
    steps.push(Step::Apply(kind));
    Some(Read {
        steps,
        needs: left.needs | right.needs | bit(kind),
        next: right.next + 1,
    })
}

impl Build {
    fn expr(&mut self, steps: &[Step]) -> Option<Expr> {
        Some(match steps {
            [Step::Take(one)] => Expr::One(*one),
            [Step::Take(a), Step::Take(b), Step::Apply(kind)] => Expr::Two(*kind, *a, *b),
            many => {
                let from = u32::try_from(self.steps.len()).ok()?;
                self.steps.extend_from_slice(many);
                let to = u32::try_from(self.steps.len()).ok()?;
                Expr::Many { from, to }
            }
        })
    }

    fn sum(&mut self, read: &Read) -> Option<Sum> {
        Some(Sum {
            expr: self.expr(&read.steps)?,
            needs: read.needs,
        })
    }

    fn computed(&mut self, ops: &[Op], chunk: &Chunk, at: usize) -> Option<(Group, usize)> {
        let read = expression(ops, chunk, at, 1)?;
        match ops.get(read.next) {
            Some(Op::JmpNot(to)) => Some((
                Group::Unless {
                    otherwise: u32::try_from(*to).ok()?,
                    test: self.sum(&read)?,
                },
                read.next + 1,
            )),
            Some(Op::Return) => Some((Group::Answer(self.sum(&read)?), read.next + 1)),
            _ if read.steps.len() > 1 => Some((Group::Push(self.sum(&read)?), read.next)),
            _ => None,
        }
    }

    fn invoked(&mut self, ops: &[Op], chunk: &Chunk, at: usize) -> Option<(Group, usize)> {
        let callee = match ops.get(at)? {
            Op::LoadGlobal(name) => Callee::Global(u32::try_from(*name).ok()?),
            Op::LoadLocal(i) => Callee::Local(u32::try_from(*i).ok()?),
            _ => return None,
        };
        let mut reads = Vec::new();
        let mut next = at + 1;
        let tail = loop {
            match ops.get(next)? {
                Op::Call(n) if *n == reads.len() => break false,
                Op::TailCall(n) if *n == reads.len() => break true,
                _ if reads.len() == MOST_ARGS => return None,
                _ => {
                    let read = expression(ops, chunk, next, 1)?;
                    next = read.next;
                    reads.push(read);
                }
            }
        };
        let needs = reads.iter().fold(0, |all, read| all | read.needs);
        let args = u32::try_from(self.args.len()).ok()?;
        for read in &reads {
            let expr = self.expr(&read.steps)?;
            self.args.push(expr);
        }
        Some((
            Group::Invoke {
                callee,
                args,
                count: u8::try_from(reads.len()).ok()?,
                needs,
                tail,
            },
            next + 1,
        ))
    }
}

fn taken(op: &Op) -> i32 {
    match op {
        Op::Call(n) => i32::try_from(*n).map_or(i32::MAX, |n| n.saturating_add(1)),
        Op::MakeList(n) => i32::try_from(*n).unwrap_or(i32::MAX),
        Op::Arith(_) => 3,
        Op::Pop | Op::StoreLocal(_) | Op::StoreCaptured(_) | Op::StoreGlobal(_) => 1,
        _ => 0,
    }
}

/// The operator loaded at `at`, when straight-line code carries it to the
/// [`Op::Arith`] that applies it.
fn held(ops: &[Op], chunk: &Chunk, at: usize) -> Option<Arith> {
    let kind = operator(&ops[at], chunk)?;
    let mut height: i32 = 1;
    for op in ops.iter().skip(at + 1).take(FAR) {
        match op {
            Op::Arith(applied) if height == 3 => return (*applied == kind).then_some(kind),
            Op::Jmp(_)
            | Op::JmpNot(_)
            | Op::JmpIf(_)
            | Op::TailCall(_)
            | Op::Return
            | Op::Halt
            | Op::PushHandler { .. }
            | Op::PopHandler => return None,
            _ if height <= taken(op) => return None,
            _ => height += op.stack_effect()?,
        }
    }
    None
}

pub(crate) fn fuse(f: &CompiledFn, chunk: &Chunk) -> Fused {
    let ops = &f.ops[..];
    let mut build = Build::default();
    let at = (0..ops.len())
        .map(|at| {
            let (group, next) = build
                .computed(ops, chunk, at)
                .or_else(|| build.invoked(ops, chunk, at))
                .or_else(|| held(ops, chunk, at).map(|kind| (Group::Hold(kind), at + 1)))
                .unwrap_or((Group::Plain, at + 1));
            Entry {
                group,
                spans: u32::try_from(next - at).unwrap_or(1),
            }
        })
        .collect();
    Fused {
        at,
        steps: build.steps.into_boxed_slice(),
        args: build.args.into_boxed_slice(),
    }
}

/// The running frame, as an expression reads it.
#[derive(Clone, Copy)]
pub(crate) struct Here<'a> {
    pub(crate) code: &'a CompiledClosure,
    pub(crate) base: usize,
}

impl Here<'_> {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn read(self, stack: &[Value], leaf: Leaf) -> Option<Num> {
        match leaf {
            Leaf::Just(n) => Some(n),
            Leaf::Local(i) => Num::of(stack.get(self.base + i as usize)?),
            Leaf::Captured(i) => self.captured(i as usize),
        }
    }

    #[inline(never)]
    fn captured(self, i: usize) -> Option<Num> {
        Num::of(&*self.code.captures.get(i)?.lock().ok()?)
    }
}

impl Fused {
    /// What `expr` comes to in `here`, or `None` when the plain instructions
    /// must say.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn sum(&self, expr: Expr, stack: &[Value], here: Here<'_>) -> Option<Num> {
        match expr {
            Expr::One(one) => here.read(stack, one),
            Expr::Two(kind, a, b) => kind.nums(here.read(stack, a)?, here.read(stack, b)?),
            Expr::Many { from, to } => self.walk(from, to, stack, here),
        }
    }

    #[inline(never)]
    fn walk(&self, from: u32, to: u32, stack: &[Value], here: Here<'_>) -> Option<Num> {
        let mut held = [Num::int(0); MOST_HELD + 2];
        let mut n = 0;
        for step in self.steps.get(from as usize..to as usize)? {
            match *step {
                Step::Take(one) => {
                    *held.get_mut(n)? = here.read(stack, one)?;
                    n += 1;
                }
                Step::Apply(kind) => {
                    n = n.checked_sub(1)?;
                    let b = *held.get(n)?;
                    let a = held.get_mut(n.checked_sub(1)?)?;
                    *a = kind.nums(*a, b)?;
                }
            }
        }
        (n == 1).then_some(held[0])
    }

    /// Push what each of `exprs` comes to, or push nothing. A local passed on
    /// as it is may hold anything.
    pub(crate) fn gather(&self, exprs: &[Expr], stack: &mut Vec<Value>, here: Here<'_>) -> bool {
        let from = stack.len();
        for expr in exprs {
            if let Some(n) = self.sum(*expr, stack, here) {
                n.push_on(stack);
                continue;
            }
            let passed = match expr {
                Expr::One(Leaf::Local(i)) => stack.get(here.base + *i as usize).cloned(),
                _ => None,
            };
            let Some(v) = passed else {
                stack.truncate(from);
                return false;
            };
            push(stack, || v);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn function(src: &str) -> (std::sync::Arc<Chunk>, Fused) {
        let forms = tatara_lisp::read_spanned(src).expect("reads");
        let chunk = super::super::compile::compile_program(&forms).expect("compiles");
        let fused = fuse(&chunk.fn_table[0], &chunk);
        (std::sync::Arc::new(chunk), fused)
    }

    fn groups(src: &str) -> Vec<Group> {
        function(src).1.at.iter().map(|e| e.group).collect()
    }

    #[test]
    fn a_test_on_a_local_is_one_group() {
        let all = groups("(define (f n) (if (< n 2) n (f (- n 1))))");
        assert!(matches!(
            all[0],
            Group::Unless {
                test: Sum {
                    expr: Expr::Two(Arith::Lt, ..),
                    ..
                },
                ..
            }
        ));
    }

    #[test]
    fn a_call_on_sums_is_one_group_and_says_when_it_is_a_tail() {
        let all = groups("(define (f n) (if (< n 2) n (f (- n 1))))");
        assert!(all.iter().any(|g| matches!(
            g,
            Group::Invoke {
                count: 1,
                tail: true,
                ..
            }
        )));
        let all = groups("(define (f n) (+ 1 (f (- n 1))))");
        assert!(all.iter().any(|g| matches!(
            g,
            Group::Invoke {
                count: 1,
                tail: false,
                ..
            }
        )));
        assert!(matches!(all[0], Group::Hold(Arith::Add)));
    }

    #[test]
    fn an_expression_deeper_than_the_registers_stays_plain() {
        let deep = (0..40).fold("n".to_string(), |e, _| format!("(+ 1 {e})"));
        let all = groups(&format!("(define (f n) {deep})"));
        assert!(!matches!(all[0], Group::Push(_) | Group::Answer(_)));
    }

    #[test]
    fn a_function_with_no_instruction_has_no_group() {
        assert!(fuse(&CompiledFn::default(), &Chunk::default())
            .at
            .is_empty());
    }
}
