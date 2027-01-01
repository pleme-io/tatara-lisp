use std::sync::{Arc, Weak};

use super::{CompiledClosure, Frame, Reach, Vm};
use crate::env::{Env, EnvStamp};
use crate::ffi::FnRegistry;
use crate::value::{NativeFn, Value};
use crate::vm::chunk::{Chunk, FnRef};
use crate::vm::fuse::{bit, Group, Num, MOST_ARGS};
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
    Turn(Arc<CompiledClosure>),
    Back(Value),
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
        stack.push(Value::Nil);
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
            let Some(frame) = frames.last_mut() else {
                break;
            };
            if !frame.plain() {
                break;
            }
            let Some(cc) = &frame.cc else {
                break;
            };
            let ops = &cc.body.ops[..];
            let fused = (frame.func_ref != FnRef::Top).then(|| cc.body.fused(&cc.chunk));
            let base = frame.locals_base;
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
                                stack.push(held(*kind));
                                left -= 1;
                                ip += 1;
                                continue;
                            }
                        }
                        Group::Push(sum) => {
                            if links.allows(sum.needs, env, registry) {
                                if let Some(n) = f.sum(sum.expr, stack, base) {
                                    stack.push(n.value());
                                    left -= spans;
                                    ip += spans;
                                    continue;
                                }
                            }
                        }
                        Group::Unless { test, otherwise } => {
                            if links.allows(test.needs, env, registry) {
                                if let Some(n) = f.sum(test.expr, stack, base) {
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
                                if let Some(n) = f.sum(sum.expr, stack, base) {
                                    left -= spans;
                                    break Next::Back(n.value());
                                }
                            }
                        }
                        Group::Invoke {
                            name,
                            args,
                            count,
                            needs,
                            tail,
                        } => 'plain: {
                            if !links.meets(env, registry) || !links.allows(*needs, env, registry) {
                                break 'plain;
                            }
                            let n = usize::from(*count);
                            let mut nums = [Num::I(0); MOST_ARGS];
                            for (num, expr) in nums.iter_mut().zip(&f.args[*args as usize..][..n]) {
                                let Some(got) = f.sum(*expr, stack, base) else {
                                    break 'plain;
                                };
                                *num = got;
                            }
                            let Some(Link {
                                code: Some(code), ..
                            }) = links.link(env, &cc.chunk, *name as usize)
                            else {
                                break 'plain;
                            };
                            if !fits(code, n) {
                                break 'plain;
                            }
                            left -= spans;
                            let tail = *tail && depth > 1;
                            if tail && Arc::ptr_eq(code, cc) {
                                let locals = code.body.locals;
                                stack.truncate(base + locals);
                                for (slot, num) in stack[base..].iter_mut().zip(&nums[..n]) {
                                    *slot = num.value();
                                }
                                for slot in &mut stack[base + n..] {
                                    *slot = Value::Nil;
                                }
                                frame.rare = None;
                                crate::closed::settle_many();
                                ip = 0;
                                continue 'run;
                            }
                            let to = if tail {
                                stack.truncate(base);
                                base
                            } else {
                                stack.len()
                            };
                            stack.extend(nums[..n].iter().map(|num| num.value()));
                            room(stack, to + code.body.locals);
                            ip += spans;
                            break 'run if tail {
                                Next::Turn(Arc::clone(code))
                            } else {
                                Next::Enter(Arc::clone(code), to)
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
                    Op::Int(n) => stack.push(Value::Int(n)),
                    Op::Nil => stack.push(Value::Nil),
                    Op::True => stack.push(Value::Bool(true)),
                    Op::False => stack.push(Value::Bool(false)),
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
                        let Some(n) = Num::of(a)
                            .zip(Num::of(b))
                            .and_then(|(a, b)| kind.nums(a, b))
                        else {
                            break Next::Stop;
                        };
                        let to = stack.len() - 3;
                        stack.truncate(to + 1);
                        stack[to] = n.value();
                    }
                    Op::Return => {
                        if depth == 1 {
                            break Next::Stop;
                        }
                        let Some(v) = stack.pop() else {
                            break Next::Stop;
                        };
                        left -= 1;
                        break Next::Back(v);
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
                    frame.cc = Some(code);
                    frame.ip = 0;
                    frame.rare = None;
                    crate::closed::settle_many();
                }
                Next::Enter(code, locals_base) => frames.push(Frame::of(code, locals_base)),
                Next::Back(v) => {
                    frames.truncate(depth - 1);
                    stack.truncate(base);
                    stack.push(v);
                }
            }
        }
        let ran = allowance - left;
        self.burned += ran;
        self.slice += ran;
    }
}
