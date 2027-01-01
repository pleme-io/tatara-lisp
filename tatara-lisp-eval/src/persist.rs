//! The persistent collections behind `Value::List` and `Value::Map`.
//!
//! **Why.** Both used to be `Arc<Vec<Value>>` / `Arc<HashMap<MapKey, Value>>`
//! with copy-on-write, and the `&[Value]` calling convention means an argument
//! is almost never uniquely held — the caller's binding is a second reference —
//! so every "update" copied the whole collection. Building a list with `append`
//! or a map with `hash-map-set` in a fold was quadratic: 1.04 / 2.49 / 10.13 s
//! for 10k / 20k / 40k list elements, 1.00 / 3.78 / 15.05 s for map entries
//! (tatara-script at 0.3.64, release). An RRB vector and a HAMT share
//! structure between versions, so the copy an update makes is O(log n) nodes,
//! not O(n) elements: 0.05 / 0.09 / 0.18 s and 0.05 / 0.11 / 0.23 s after.
//!
//! **Value semantics are unchanged.** Each version is immutable once another
//! reference can see it; an update produces a new version and leaves the old
//! one intact, exactly as the copy did. `tests/persistent.rs` holds that
//! against a model of the old representation on a seeded corpus.
//!
//! **A typed surface over `imbl`**, so no consumer names the third-party type:
//! the representation can change again without touching them. The outer `Arc`
//! in `Value` stays, because the interpreter reads a collection's uniqueness
//! (`Value::is_unique`, the frame-release walk in `env.rs`) and an in-place
//! update of a uniquely held version is still the cheapest update of all.
//!
//! **Few items are held exactly.** An RRB leaf reserves room for 64 elements
//! and a HAMT node for 32 entries, whatever they hold, so a list of three
//! cost 4.2 KB and a record of three fields 3.5 KB (measured 2027-01-01, on
//! 200,000 of each). A program's values are mostly small, so up to
//! [`FEW_ITEMS`] elements and [`FEW_ENTRIES`] entries sit in one block of
//! their own size, which an update copies: that is no more than the one node
//! an update of the tree copies too. `tests/few.rs` holds the bytes.

use std::fmt;
use std::ops::Index;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::value::{MapKey, Value};

/// The most elements a list holds in one block of their own size.
pub const FEW_ITEMS: usize = 32;

/// The most entries a map holds in one block, searched from its start.
pub const FEW_ENTRIES: usize = 16;

/// A tree whose nodes another version may hold too. `shared` is set on both
/// sides whenever it is cloned, sliced or built from another, never cleared:
/// one it was never set on holds every node alone, so what is in it is
/// reachable through it and no other version.
#[derive(Default)]
struct Tree<T> {
    nodes: T,
    shared: AtomicBool,
}

impl<T> Tree<T> {
    fn alone(nodes: T) -> Box<Self> {
        Box::new(Tree {
            nodes,
            shared: AtomicBool::new(false),
        })
    }

    fn beside(nodes: T) -> Box<Self> {
        Box::new(Tree {
            nodes,
            shared: AtomicBool::new(true),
        })
    }

    fn share(&self) {
        self.shared.store(true, Ordering::Relaxed);
    }

    fn sole(&self) -> bool {
        !self.shared.load(Ordering::Relaxed)
    }
}

impl<T: Clone> Clone for Tree<T> {
    fn clone(&self) -> Self {
        self.share();
        Tree {
            nodes: self.nodes.clone(),
            shared: AtomicBool::new(true),
        }
    }
}

type Nodes = imbl::Vector<Value>;

#[derive(Clone)]
enum Items {
    Few(Vec<Value>),
    Many(Box<Tree<Nodes>>),
}

/// A persistent vector: O(1) clone past [`FEW_ITEMS`], amortized O(1)
/// `push_back`, O(log n) indexed read, split and concatenation.
#[derive(Clone)]
pub struct List(Items);

impl Drop for List {
    fn drop(&mut self) {
        let plain = match &self.0 {
            Items::Few(xs) => !xs.iter().any(crate::deep::nests),
            Items::Many(_) => false,
        };
        if !plain {
            crate::deep::release(std::mem::replace(&mut self.0, Items::Few(Vec::new())));
        }
    }
}

impl Default for List {
    fn default() -> Self {
        List(Items::Few(Vec::new()))
    }
}

impl List {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        match &self.0 {
            Items::Few(xs) => xs.len(),
            Items::Many(t) => t.nodes.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether no other list shares this one's tree nodes: it was never
    /// cloned, sliced or built from another. What lets the release proof
    /// count through a list only its frames hold. A list of few items has no
    /// node to share: a copy of it holds each element by a count of its own.
    #[must_use]
    pub fn sole(&self) -> bool {
        match &self.0 {
            Items::Few(_) => true,
            Items::Many(t) => t.sole(),
        }
    }

    pub fn iter(&self) -> Iter<'_> {
        match &self.0 {
            Items::Few(xs) => Iter::Few(xs.iter()),
            Items::Many(t) => Iter::Many(t.nodes.iter()),
        }
    }

    #[must_use]
    pub fn get(&self, index: usize) -> Option<&Value> {
        match &self.0 {
            Items::Few(xs) => xs.get(index),
            Items::Many(t) => t.nodes.get(index),
        }
    }

    #[must_use]
    pub fn first(&self) -> Option<&Value> {
        match &self.0 {
            Items::Few(xs) => xs.first(),
            Items::Many(t) => t.nodes.front(),
        }
    }

    #[must_use]
    pub fn last(&self) -> Option<&Value> {
        match &self.0 {
            Items::Few(xs) => xs.last(),
            Items::Many(t) => t.nodes.back(),
        }
    }

    /// The tree of this list, which its few items become when there is none.
    fn nodes(&mut self) -> &mut Nodes {
        if let Items::Few(xs) = &mut self.0 {
            let nodes = std::mem::take(xs).into_iter().collect();
            self.0 = Items::Many(Tree::alone(nodes));
        }
        match &mut self.0 {
            Items::Many(t) => &mut t.nodes,
            Items::Few(_) => unreachable!("the few items became a tree"),
        }
    }

    pub fn push_back(&mut self, value: Value) {
        match &mut self.0 {
            Items::Few(xs) if xs.len() < FEW_ITEMS => xs.push(value),
            _ => self.nodes().push_back(value),
        }
    }

    pub fn push_front(&mut self, value: Value) {
        match &mut self.0 {
            Items::Few(xs) if xs.len() < FEW_ITEMS => xs.insert(0, value),
            _ => self.nodes().push_front(value),
        }
    }

    /// Append every element of `other`, sharing its structure.
    ///
    /// A short `other` is pushed element by element: RRB concatenation is
    /// O(log n) but with a large constant, and `(append acc (list x))` — the
    /// shape a fold builds with — appends one element at a time. Measured on
    /// that fold at 40k elements (release): 1.48 s concatenating every
    /// time, 0.18 s with this path.
    pub fn append(&mut self, mut other: List) {
        if self.is_empty() {
            *self = other;
            return;
        }
        match std::mem::replace(&mut other.0, Items::Few(Vec::new())) {
            Items::Few(xs) => self.extend(xs),
            Items::Many(t) if t.nodes.len() <= FEW_ITEMS => self.extend(t.nodes),
            Items::Many(t) => {
                let sole = t.sole();
                self.nodes().append(t.nodes);
                if let (false, Items::Many(own)) = (sole, &self.0) {
                    own.share();
                }
            }
        }
    }

    /// `count` elements from `start` on, both inside the list.
    fn part(&self, start: usize, count: usize) -> List {
        match &self.0 {
            Items::Few(xs) => List(Items::Few(xs[start..start + count].to_vec())),
            Items::Many(t) if count <= FEW_ITEMS => List(Items::Few(
                (start..start + count).map(|i| t.nodes[i].clone()).collect(),
            )),
            Items::Many(t) => {
                t.share();
                List(Items::Many(Tree::beside(if start == 0 {
                    t.nodes.take(count)
                } else {
                    t.nodes.skip(start)
                })))
            }
        }
    }

    /// The elements from `start` on, sharing structure with `self`.
    #[must_use]
    pub fn skip(&self, start: usize) -> List {
        let start = start.min(self.len());
        self.part(start, self.len() - start)
    }

    /// The first `count` elements, sharing structure with `self`.
    #[must_use]
    pub fn take(&self, count: usize) -> List {
        self.part(0, count.min(self.len()))
    }

    #[must_use]
    pub fn to_vec(&self) -> Vec<Value> {
        match &self.0 {
            Items::Few(xs) => xs.clone(),
            Items::Many(t) => t.nodes.iter().cloned().collect(),
        }
    }

    /// Whether the two share one representation — the cheap identity test
    /// `eq?` answers with.
    #[must_use]
    pub fn ptr_eq(&self, other: &List) -> bool {
        match (&self.0, &other.0) {
            (Items::Few(a), Items::Few(b)) => std::ptr::eq(a.as_slice(), b.as_slice()),
            (Items::Many(a), Items::Many(b)) => a.nodes.ptr_eq(&b.nodes),
            _ => false,
        }
    }
}

impl Index<usize> for List {
    type Output = Value;
    fn index(&self, index: usize) -> &Value {
        match &self.0 {
            Items::Few(xs) => &xs[index],
            Items::Many(t) => &t.nodes[index],
        }
    }
}

impl From<Vec<Value>> for List {
    fn from(mut v: Vec<Value>) -> Self {
        if v.len() <= FEW_ITEMS {
            v.shrink_to_fit();
            List(Items::Few(v))
        } else {
            List(Items::Many(Tree::alone(v.into_iter().collect())))
        }
    }
}

impl FromIterator<Value> for List {
    fn from_iter<I: IntoIterator<Item = Value>>(iter: I) -> Self {
        let mut rest = iter.into_iter();
        if rest.size_hint().0 > FEW_ITEMS {
            return List(Items::Many(Tree::alone(rest.collect())));
        }
        let first: Vec<Value> = rest.by_ref().take(FEW_ITEMS).collect();
        let mut out = List::from(first);
        out.extend(rest);
        out
    }
}

impl Extend<Value> for List {
    fn extend<I: IntoIterator<Item = Value>>(&mut self, iter: I) {
        let mut rest = iter.into_iter();
        if let Items::Few(xs) = &mut self.0 {
            let room = FEW_ITEMS - xs.len();
            if rest.size_hint().0 <= room {
                xs.extend(rest.by_ref().take(room));
            }
        }
        if let Some(x) = rest.next() {
            let nodes = self.nodes();
            nodes.push_back(x);
            nodes.extend(rest);
        }
    }
}

/// The elements of a list, borrowed.
#[derive(Clone)]
pub enum Iter<'a> {
    Few(std::slice::Iter<'a, Value>),
    Many(imbl::vector::Iter<'a, Value, imbl::shared_ptr::DefaultSharedPtr>),
}

/// The elements of a list that is given up.
pub enum IntoIter {
    Few(std::vec::IntoIter<Value>),
    Many(imbl::vector::ConsumingIter<Value, imbl::shared_ptr::DefaultSharedPtr>),
}

macro_rules! walked {
    ($name:ty, $item:ty $(, $a:lifetime)?) => {
        impl$(<$a>)? Iterator for $name {
            type Item = $item;
            fn next(&mut self) -> Option<Self::Item> {
                match self {
                    Self::Few(it) => it.next(),
                    Self::Many(it) => it.next(),
                }
            }
            fn size_hint(&self) -> (usize, Option<usize>) {
                match self {
                    Self::Few(it) => it.size_hint(),
                    Self::Many(it) => it.size_hint(),
                }
            }
            fn fold<B, F: FnMut(B, Self::Item) -> B>(self, init: B, f: F) -> B {
                match self {
                    Self::Few(it) => it.fold(init, f),
                    Self::Many(it) => it.fold(init, f),
                }
            }
        }
        impl$(<$a>)? DoubleEndedIterator for $name {
            fn next_back(&mut self) -> Option<Self::Item> {
                match self {
                    Self::Few(it) => it.next_back(),
                    Self::Many(it) => it.next_back(),
                }
            }
        }
        impl$(<$a>)? ExactSizeIterator for $name {}
        impl$(<$a>)? std::iter::FusedIterator for $name {}
    };
}

walked!(Iter<'a>, &'a Value, 'a);
walked!(IntoIter, Value);

impl<'a> IntoIterator for &'a List {
    type Item = &'a Value;
    type IntoIter = Iter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl IntoIterator for List {
    type Item = Value;
    type IntoIter = IntoIter;
    fn into_iter(mut self) -> Self::IntoIter {
        match std::mem::replace(&mut self.0, Items::Few(Vec::new())) {
            Items::Few(xs) => IntoIter::Few(xs.into_iter()),
            Items::Many(t) => IntoIter::Many(t.nodes.into_iter()),
        }
    }
}

impl fmt::Debug for List {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

type Hashed = imbl::HashMap<MapKey, Value>;

#[derive(Clone)]
enum Entries {
    Few(Vec<(MapKey, Value)>),
    Many(Box<Tree<Hashed>>),
}

/// A persistent hash map: O(1) clone past [`FEW_ENTRIES`], O(log n) insert,
/// remove and lookup. Iteration order is unspecified, as it was for the
/// `HashMap` it replaces.
#[derive(Clone)]
pub struct Map(Entries);

impl Drop for Map {
    fn drop(&mut self) {
        let plain = match &self.0 {
            Entries::Few(rows) => !rows.iter().any(|(_, v)| crate::deep::nests(v)),
            Entries::Many(_) => false,
        };
        if !plain {
            crate::deep::release(std::mem::replace(&mut self.0, Entries::Few(Vec::new())));
        }
    }
}

impl Default for Map {
    fn default() -> Self {
        Map(Entries::Few(Vec::new()))
    }
}

/// Where a key stands among few entries.
fn place(rows: &[(MapKey, Value)], key: &MapKey) -> Option<usize> {
    rows.iter().position(|(k, _)| k == key)
}

impl Map {
    #[must_use]
    pub fn sole(&self) -> bool {
        match &self.0 {
            Entries::Few(_) => true,
            Entries::Many(t) => t.sole(),
        }
    }

    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        match &self.0 {
            Entries::Few(rows) => rows.len(),
            Entries::Many(t) => t.nodes.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn get(&self, key: &MapKey) -> Option<&Value> {
        match &self.0 {
            Entries::Few(rows) => place(rows, key).map(|i| &rows[i].1),
            Entries::Many(t) => t.nodes.get(key),
        }
    }

    #[must_use]
    pub fn contains_key(&self, key: &MapKey) -> bool {
        self.get(key).is_some()
    }

    pub fn insert(&mut self, key: MapKey, value: Value) -> Option<Value> {
        if let Entries::Few(rows) = &mut self.0 {
            if let Some(i) = place(rows, &key) {
                return Some(std::mem::replace(&mut rows[i].1, value));
            }
            if rows.len() < FEW_ENTRIES {
                rows.push((key, value));
                return None;
            }
            let nodes = std::mem::take(rows).into_iter().collect();
            self.0 = Entries::Many(Tree::alone(nodes));
        }
        match &mut self.0 {
            Entries::Many(t) => t.nodes.insert(key, value),
            Entries::Few(_) => unreachable!("the few entries became a tree"),
        }
    }

    pub fn remove(&mut self, key: &MapKey) -> Option<Value> {
        match &mut self.0 {
            Entries::Few(rows) => place(rows, key).map(|i| rows.remove(i).1),
            Entries::Many(t) => t.nodes.remove(key),
        }
    }

    pub fn iter(&self) -> MapIter<'_> {
        match &self.0 {
            Entries::Few(rows) => MapIter::Few(rows.iter()),
            Entries::Many(t) => MapIter::Many(t.nodes.iter()),
        }
    }

    pub fn sorted_iter(&self) -> impl Iterator<Item = (&MapKey, &Value)> + '_ {
        let mut entries: Vec<(&MapKey, &Value)> = self.iter().collect();
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
        entries.into_iter()
    }

    pub fn keys(&self) -> impl Iterator<Item = &MapKey> + '_ {
        self.iter().map(|(k, _)| k)
    }

    pub fn values(&self) -> impl Iterator<Item = &Value> + '_ {
        self.iter().map(|(_, v)| v)
    }
}

/// The entries of a map, borrowed.
pub enum MapIter<'a> {
    Few(std::slice::Iter<'a, (MapKey, Value)>),
    Many(imbl::hashmap::Iter<'a, MapKey, Value, imbl::shared_ptr::DefaultSharedPtr>),
}

impl<'a> Iterator for MapIter<'a> {
    type Item = (&'a MapKey, &'a Value);
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Few(it) => it.next().map(|(k, v)| (k, v)),
            Self::Many(it) => it.next(),
        }
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Few(it) => it.size_hint(),
            Self::Many(it) => it.size_hint(),
        }
    }
}

impl ExactSizeIterator for MapIter<'_> {}

/// The entries of a map that is given up.
pub enum MapIntoIter {
    Few(std::vec::IntoIter<(MapKey, Value)>),
    Many(imbl::hashmap::ConsumingIter<(MapKey, Value), imbl::shared_ptr::DefaultSharedPtr>),
}

impl Iterator for MapIntoIter {
    type Item = (MapKey, Value);
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Few(it) => it.next(),
            Self::Many(it) => it.next(),
        }
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Few(it) => it.size_hint(),
            Self::Many(it) => it.size_hint(),
        }
    }
}

impl ExactSizeIterator for MapIntoIter {}

impl IntoIterator for Map {
    type Item = (MapKey, Value);
    type IntoIter = MapIntoIter;
    fn into_iter(mut self) -> Self::IntoIter {
        match std::mem::replace(&mut self.0, Entries::Few(Vec::new())) {
            Entries::Few(rows) => MapIntoIter::Few(rows.into_iter()),
            Entries::Many(t) => MapIntoIter::Many(t.nodes.into_iter()),
        }
    }
}

impl FromIterator<(MapKey, Value)> for Map {
    fn from_iter<I: IntoIterator<Item = (MapKey, Value)>>(iter: I) -> Self {
        let rest = iter.into_iter();
        let mut rows = Map(Entries::Few(Vec::with_capacity(
            rest.size_hint().0.min(FEW_ENTRIES),
        )));
        rows.extend(rest);
        if let Entries::Few(held) = &mut rows.0 {
            held.shrink_to_fit();
        }
        rows
    }
}

impl Extend<(MapKey, Value)> for Map {
    fn extend<I: IntoIterator<Item = (MapKey, Value)>>(&mut self, iter: I) {
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}

impl From<std::collections::HashMap<MapKey, Value>> for Map {
    fn from(m: std::collections::HashMap<MapKey, Value>) -> Self {
        m.into_iter().collect()
    }
}

impl fmt::Debug for Map {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.sorted_iter()).finish()
    }
}
