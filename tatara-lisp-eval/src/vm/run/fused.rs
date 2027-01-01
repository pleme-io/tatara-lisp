use std::sync::{Arc, Weak};

use super::{Code, CompiledClosure, Frame, Reach, Vm};
use crate::env::{Env, EnvStamp};
use crate::ffi::FnRegistry;
use crate::value::{NativeFn, Value};
use crate::vm::chunk::{Chunk, FnRef};
use crate::vm::fuse::{bit, push, Callee, Group, Here, Num, MOST_ARGS};
use crate::vm::op::{Arith, Op};

const FEWEST: usize = 16;

const MOST: usize = 1024;

/// What the stack holds where an operator was loaded that its [`Op::Arith`] is
/// sure to apply: a NaN no arithmetic makes, so loading `+` counts nothing.
const HELD: u64 = 0x7ffc_6f70_6572_0000;

#[inline]
fn held(kind: Arith) -> Value {
    Value::Float(f64::from_bits(HELD | kind as u64))
}

#[inline]
fn holds(v: &Value, kind: Arith) -> bool {
    matches!(v, Value::Float(x) if x.to_bits() == HELD | kind as u64)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn both(kind: Arith, a: &Value, b: &Value) -> Option<Num> {
    kind.nums(Num::of(a)?, Num::of(b)?)
}

struct Link {
    chunk: usize,
    name: usize,
    value: Value,
    code: Option<Arc<CompiledClosure>>,
    _pin: Weak<Chunk>,
}

/// The globals this VM has read since anything was last written to them.
#[derive(Default)]
pub(super) struct Links {
    stamp: Option<EnvStamp>,
    revision: u64,
    asked: u16,
    sound: u16,
    table: Vec<Option<Link>>,
}

impl Links {
    /// Whether what is here may answer for `env`, once what is stale is gone.
    #[inline]
    fn meets<H>(&mut self, env: &Env, registry: &FnRegistry<H>) -> bool {
        match &self.stamp {
            Some(stamp) if env.still(stamp) && self.revision == registry.revision() => true,
            _ => self.start(env, registry),
        }
    }

    #[cold]
    fn start<H>(&mut self, env: &Env, registry: &FnRegistry<H>) -> bool {
        self.stamp = env.stamp();
        self.revision = registry.revision();
        self.asked = 0;
        self.sound = 0;
        self.table.fill_with(|| None);
        self.stamp.is_some()
    }

    #[inline]
    fn allows<H>(&mut self, needs: u16, env: &Env, registry: &FnRegistry<H>) -> bool {
        needs & !self.sound == 0 || (needs & !self.asked != 0 && self.ask(needs, env, registry))
    }

    #[cold]
    fn ask<H>(&mut self, needs: u16, env: &Env, registry: &FnRegistry<H>) -> bool {
        for kind in Arith::ALL {
            if needs & bit(kind) & !self.asked == 0 {
                continue;
            }
            self.asked |= bit(kind);
            let own = env.lookup(kind.name()).is_some_and(|v| {
                matches!(v, Value::NativeFn(f)
                    if &*f.name == kind.name() && f.arity.check(2).is_ok())
            });
            if own && registry.operator_intact(kind) {
                self.sound |= bit(kind);
            }
        }
        needs & !self.sound == 0
    }

    #[inline]
    fn slot(&self, chunk: usize, name: usize) -> usize {
        (name ^ (chunk >> 5)) & self.table.len().wrapping_sub(1)
    }

    #[inline]
    fn link(&mut self, env: &Env, chunk: &Arc<Chunk>, name: usize) -> Option<&Link> {
        let key = Arc::as_ptr(chunk) as usize;
        let at = self.slot(key, name);
        let found = matches!(self.table.get(at), Some(Some(l)) if l.name == name && l.chunk == key);
        let at = if found {
            at
        } else {
            self.read(env, chunk, name)?
        };
        self.table.get(at)?.as_ref()
    }

    #[cold]
    fn read(&mut self, env: &Env, chunk: &Arc<Chunk>, name: usize) -> Option<usize> {
        let value = env.lookup(chunk.names.names.get(name)?)?;
        let code = match &value {
            Value::Foreign(any) => Arc::clone(any).downcast::<CompiledClosure>().ok(),
            _ => None,
        };
        let key = Arc::as_ptr(chunk) as usize;
        loop {
            let at = self.slot(key, name);
            match self.table.get(at) {
                Some(Some(_)) if self.table.len() < MOST => self.grow(),
                None => self.grow(),
                _ => {
                    self.table[at] = Some(Link {
                        chunk: key,
                        name,
                        value,
                        code,
                        _pin: Arc::downgrade(chunk),
                    });
                    return Some(at);
                }
            }
        }
    }

    fn grow(&mut self) {
        let size = (self.table.len() * 2).max(FEWEST);
        let old = std::mem::take(&mut self.table);
        self.table.resize_with(size, || None);
        for link in old.into_iter().flatten() {
            let at = self.slot(link.chunk, link.name);
            self.table[at] = Some(link);
        }
    }
}

enum Next {
    Stop,
    Enter(Arc<CompiledClosure>, usize),
    Again(usize),
    Turn(Arc<CompiledClosure>),
    Back,
    Say(Num),
}

#[inline]
fn copy(v: &Value) -> Value {
    match v {
        Value::Int(n) => Value::Int(*n),
        other => other.clone(),
    }
}

#[inline]
fn room(stack: &mut Vec<Value>, to: usize) {
    while stack.len() < to {
        push(stack, || Value::Nil);
    }
}

impl Vm {
    fn allowance(&self) -> usize {
        let fuel = self
            .budget
            .fuel
            .map_or(usize::MAX, |limit| limit.saturating_sub(self.burned));
        let slice = self
            .budget
            .quantum
            .map_or(usize::MAX, |q| q.max(1).saturating_sub(self.slice));
        fuel.min(slice)
    }

    /// Put back the function a held operator stands for, for the plain
    /// instruction that calls it.
    pub(super) fn named<H: 'static>(&mut self, kind: Arith, registry: &FnRegistry<H>) {
        let Some(at) = self.stack.len().checked_sub(3) else {
            return;
        };
        if let (true, Some(entry)) = (holds(&self.stack[at], kind), registry.lookup(kind.name())) {
            self.stack[at] = Value::NativeFn(Arc::new(NativeFn {
                name: Arc::clone(&entry.name),
                arity: entry.arity,
            }));
        }
    }

    /// Run until an instruction only the plain loop can run, leaving that one
    /// unrun. Every budget is charged for the plain instructions it covered.
    #[allow(clippy::too_many_lines)]
    pub(super) fn run_fused<H: 'static, R: Reach<H>>(&mut self, interp: &R) {
        let env = interp.globals();
        let registry = interp.registry();
        let allowance = self.allowance();
        let deepest = self.budget.max_depth.unwrap_or(usize::MAX);
        let Self {
            stack,
            frames,
            links,
            scoped,
            ..
        } = self;
        if !links.meets(env, registry) {
            return;
        }
        let scoped = *scoped;
        let fits = |code: &CompiledClosure, n: usize| {
            code.body.rest.is_none()
                && code.body.params.len() == n
                && !(scoped && code.globals.frame_depth() > 1)
        };
        let mut left = allowance;
        loop {
            let depth = frames.len();
            if depth > deepest {
                break;
            }
            let Some((frame, below)) = frames.split_last_mut() else {
                break;
            };
            if !frame.plain() {
                break;
            }
            let (cc, owner) = match &frame.cc {
                Code::Own(cc) => (cc, depth - 1),
                Code::Same(i) => match below.get(*i).map(|f| &f.cc) {
                    Some(Code::Own(cc)) => (cc, *i),
                    _ => break,
                },
                Code::Gone => break,
            };
            let ops = &cc.body.ops[..];
            let fused = (frame.func_ref != FnRef::Top).then(|| cc.body.fused(&cc.chunk));
            let base = frame.locals_base;
            let here = Here { code: cc, base };
            let mut ip = frame.ip;
            let next = 'run: loop {
                let entry = fused.and_then(|f| Some((f, f.at.get(ip)?)));
                if let Some((f, entry)) = entry {
                    let spans = entry.spans as usize;
                    if spans > left {
                        break Next::Stop;
                    }
                    match &entry.group {
                        Group::Plain => {}
                        Group::Hold(kind) => {
                            if links.allows(bit(*kind), env, registry) {
                                push(stack, || held(*kind));
                                left -= 1;
                                ip += 1;
                                continue;
                            }
                        }
                        Group::Push(sum) => {
                            if links.allows(sum.needs, env, registry) {
                                if let Some(n) = f.sum(sum.expr, stack, here) {
                                    n.push_on(stack);
                                    left -= spans;
                                    ip += spans;
                                    continue;
                                }
                            }
                        }
                        Group::Unless { test, otherwise } => {
                            if links.allows(test.needs, env, registry) {
                                if let Some(n) = f.sum(test.expr, stack, here) {
                                    left -= spans;
                                    ip = if n.truthy() {
                                        ip + spans
                                    } else {
                                        *otherwise as usize
                                    };
                                    continue;
                                }
                            }
                        }
                        Group::Answer(sum) => {
                            if depth > 1 && links.allows(sum.needs, env, registry) {
                                if let Some(n) = f.sum(sum.expr, stack, here) {
                                    left -= spans;
                                    break Next::Say(n);
                                }
                            }
                        }
                        Group::Invoke {
                            callee,
                            args,
                            count,
                            needs,
                            tail,
                        } => 'plain: {
                            if !links.meets(env, registry) || !links.allows(*needs, env, registry) {
                                break 'plain;
                            }
                            let found = match callee {
                                Callee::Global(name) => {
                                    match links.link(env, &cc.chunk, *name as usize) {
                                        Some(Link {
                                            code: Some(code), ..
                                        }) => Ok(code),
                                        _ => break 'plain,
                                    }
                                }
                                Callee::Local(i) => match stack.get(base + *i as usize) {
                                    Some(Value::Foreign(any)) => {
                                        match Arc::clone(any).downcast::<CompiledClosure>() {
                                            Ok(code) => Err(code),
                                            Err(_) => break 'plain,
                                        }
                                    }
                                    _ => break 'plain,
                                },
                            };
                            let code = match &found {
                                Ok(code) => *code,
                                Err(code) => code,
                            };
                            let n = usize::from(*count);
                            if !fits(code, n) {
                                break 'plain;
                            }
                            let exprs = &f.args[*args as usize..][..n];
                            let again = Arc::ptr_eq(code, cc);
                            let tail = *tail && depth > 1;
                            let mut nums = [Num::int(0); MOST_ARGS];
                            let mut scalar = true;
                            for (num, expr) in nums.iter_mut().zip(exprs) {
                                let Some(got) = f.sum(*expr, stack, here) else {
                                    scalar = false;
                                    break;
                                };
                                *num = got;
                            }
                            if scalar && tail && again {
                                left -= spans;
                                stack.truncate(base + code.body.locals);
                                for (slot, num) in stack[base..].iter_mut().zip(&nums[..n]) {
                                    num.put(slot);
                                }
                                for slot in &mut stack[base + n..] {
                                    *slot = Value::Nil;
                                }
                                frame.rare = None;
                                crate::closed::settle_many();
                                ip = 0;
                                continue 'run;
                            }
                            let to = stack.len();
                            if scalar {
                                for num in &nums[..n] {
                                    num.push_on(stack);
                                }
                            } else if !f.gather(exprs, stack, here) {
                                break 'plain;
                            }
                            left -= spans;
                            ip += spans;
                            if tail {
                                for i in 0..n {
                                    stack.swap(base + i, to + i);
                                }
                                stack.truncate(base + n);
                                room(stack, base + code.body.locals);
                                if again {
                                    frame.rare = None;
                                    crate::closed::settle_many();
                                    ip = 0;
                                    continue 'run;
                                }
                            } else {
                                room(stack, to + code.body.locals);
                                if again {
                                    break 'run Next::Again(to);
                                }
                            }
                            let code = match found {
                                Ok(code) => Arc::clone(code),
                                Err(code) => code,
                            };
                            break 'run if tail {
                                Next::Turn(code)
                            } else {
                                Next::Enter(code, to)
                            };
                        }
                    }
                }
                if left == 0 {
                    break Next::Stop;
                }
                let Some(op) = ops.get(ip) else {
                    break Next::Stop;
                };
                match *op {
                    Op::LoadLocal(i) => {
                        let Some(v) = stack.get(base + i).map(copy) else {
                            break Next::Stop;
                        };
                        stack.push(v);
                    }
                    Op::StoreLocal(i) => {
                        if base + i + 1 >= stack.len() {
                            break Next::Stop;
                        }
                        let Some(v) = stack.pop() else {
                            break Next::Stop;
                        };
                        stack[base + i] = v;
                    }
                    Op::Int(n) => push(stack, || Value::Int(n)),
                    Op::Nil => push(stack, || Value::Nil),
                    Op::True => push(stack, || Value::Bool(true)),
                    Op::False => push(stack, || Value::Bool(false)),
                    Op::Const(i) => stack.push(copy(cc.chunk.consts.get(i))),
                    Op::LoadCaptured(i) => {
                        let Some(v) = cc
                            .captures
                            .get(i)
                            .and_then(|c| Some(copy(&*c.lock().ok()?)))
                        else {
                            break Next::Stop;
                        };
                        stack.push(v);
                    }
                    Op::LoadGlobal(name) => {
                        if !links.meets(env, registry) {
                            break Next::Stop;
                        }
                        let Some(link) = links.link(env, &cc.chunk, name) else {
                            break Next::Stop;
                        };
                        stack.push(copy(&link.value));
                    }
                    Op::Pop => {
                        if stack.pop().is_none() {
                            break Next::Stop;
                        }
                    }
                    Op::Dup => {
                        let Some(v) = stack.last().map(copy) else {
                            break Next::Stop;
                        };
                        stack.push(v);
                    }
                    Op::Jmp(to) => {
                        if to <= ip && !links.meets(env, registry) {
                            break Next::Stop;
                        }
                        left -= 1;
                        ip = to;
                        continue;
                    }
                    Op::JmpNot(to) | Op::JmpIf(to) => {
                        let Some(v) = stack.pop() else {
                            break Next::Stop;
                        };
                        left -= 1;
                        ip = if v.is_truthy() == matches!(op, Op::JmpIf(_)) {
                            to
                        } else {
                            ip + 1
                        };
                        continue;
                    }
                    Op::Arith(kind) => {
                        let [.., callee, a, b] = &stack[..] else {
                            break Next::Stop;
                        };
                        if !holds(callee, kind) {
                            break Next::Stop;
                        }
                        let Some(n) = both(kind, a, b) else {
                            break Next::Stop;
                        };
                        let to = stack.len() - 3;
                        stack.truncate(to + 1);
                        n.put(&mut stack[to]);
                    }
                    Op::Return => {
                        if depth == 1 {
                            break Next::Stop;
                        }
                        if stack.len() <= base {
                            break Next::Stop;
                        }
                        left -= 1;
                        break Next::Back;
                    }
                    Op::Call(n) | Op::TailCall(n) => {
                        let Some(at) = stack.len().checked_sub(n + 1) else {
                            break Next::Stop;
                        };
                        if !matches!(stack[at], Value::Foreign(_)) {
                            break Next::Stop;
                        }
                        let Value::Foreign(any) = std::mem::replace(&mut stack[at], Value::Nil)
                        else {
                            break Next::Stop;
                        };
                        let code = match any.downcast::<CompiledClosure>() {
                            Ok(code) if fits(&code, n) => code,
                            Ok(code) => {
                                stack[at] = Value::Foreign(code);
                                break Next::Stop;
                            }
                            Err(any) => {
                                stack[at] = Value::Foreign(any);
                                break Next::Stop;
                            }
                        };
                        left -= 1;
                        ip += 1;
                        if matches!(op, Op::TailCall(_)) && depth > 1 {
                            stack.drain(base..=at);
                            room(stack, base + code.body.locals);
                            break Next::Turn(code);
                        }
                        for i in at..at + n {
                            stack.swap(i, i + 1);
                        }
                        stack.pop();
                        room(stack, at + code.body.locals);
                        break Next::Enter(code, at);
                    }
                    Op::StoreCaptured(_)
                    | Op::StoreGlobal(_)
                    | Op::MakeClosure(_)
                    | Op::MakeList(_)
                    | Op::EvalSexp(_)
                    | Op::PushHandler { .. }
                    | Op::PopHandler
                    | Op::Halt => break Next::Stop,
                }
                left -= 1;
                ip += 1;
            };
            frame.ip = ip;
            match next {
                Next::Stop => break,
                Next::Turn(code) => {
                    frame.func_ref = FnRef::Table(code.fn_index);
                    frame.stack_base = base + code.body.locals;
                    frame.cc = Code::Own(code);
                    frame.ip = 0;
                    frame.rare = None;
                    crate::closed::settle_many();
                }
                Next::Enter(code, locals_base) => push(frames, || Frame::of(code, locals_base)),
                Next::Again(locals_base) => {
                    let (func_ref, locals) = (frame.func_ref, frame.stack_base - base);
                    push(frames, || Frame {
                        cc: Code::Same(owner),
                        func_ref,
                        ip: 0,
                        locals_base,
                        stack_base: locals_base + locals,
                        rare: None,
                        ended: crate::closed::mark(),
                    });
                }
                Next::Say(n) => {
                    frames.truncate(depth - 1);
                    stack.truncate(base);
                    n.push_on(stack);
                }
                Next::Back => {
                    frames.truncate(depth - 1);
                    let last = stack.len() - 1;
                    stack.swap(base, last);
                    stack.truncate(base + 1);
                }
            }
        }
        let ran = allowance - left;
        self.burned += ran;
        self.slice += ran;
    }
}
