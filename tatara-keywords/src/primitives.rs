//! The THIRD namespace: a factory's primitives, registered once and gated.
//!
//! A software factory grows its own vocabulary (work orders, judges, ladders,
//! subjects, gates). Left alone that vocabulary drifts: two names come to mean
//! one thing, one name comes to mean two, and code mints a subject or a rule
//! that no document explains. This module reads one typed registry, authored
//! as tatara-lisp (`(defprimitives …)`), and decides four things by set
//! arithmetic, with no judgement call:
//!
//! 1. **one name, one entry** — a name or alias claimed by two entries;
//! 2. **one meaning, one entry** — two entries with the same `:meaning` key;
//! 3. **closed fields** — a `:department` or `:status` outside its closed set, or an
//!    empty `:gloss`;
//! 4. **nothing unregistered** — every token a watched surface carries (a rule
//!    id in a design doc, a message subject in code) is covered by an entry,
//!    and a registry table in a document lists exactly the registered names.
//!
//! A watched file that is absent is reported UNEVALUATED, never clean, and a
//! run in which no watched file could be read refuses to report at all: a
//! gate that read nothing must not go green.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use tatara_lisp::DeriveTataraDomain;

/// The comparison key of a name, alias or meaning: trimmed and lowercased,
/// punctuation kept, because a subject's dots are its structure.
#[must_use]
pub fn key(s: &str) -> String {
    s.trim().to_lowercase()
}

/// The closed set of departments a factory primitive belongs to.
pub const DEPARTMENTS: [&str; 8] = [
    "spec",
    "generation",
    "gate",
    "event",
    "controller",
    "infra-leaf",
    "model-socket",
    "measure",
];

/// The closed set of build states.
pub const STATUSES: [&str; 3] = ["shipped", "designed", "unbuilt"];

/// The closed set of token tails a watched surface can carry.
pub const TAILS: [&str; 2] = ["digits", "subject"];

/// One registered primitive.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq, Default)]
pub struct Primitive {
    /// The name of record, as code and documents spell it.
    pub name: String,
    /// A short key for the one job this entry does; two entries may not share it.
    pub meaning: String,
    /// One line that teaches the job.
    pub gloss: String,
    /// One of [`DEPARTMENTS`].
    #[serde(alias = "layer")]
    pub department: String,
    /// The naming family, or `plain` for an English term of a closed set.
    #[serde(default)]
    pub family: String,
    /// The language the primitive is written in.
    #[serde(default)]
    pub language: String,
    /// Repo and path of its home.
    #[serde(default)]
    pub home: String,
    /// Who reads, calls or subscribes to it.
    #[serde(default)]
    pub consumers: Vec<String>,
    /// One of [`STATUSES`].
    pub status: String,
    /// Other spellings in use for this same entry.
    #[serde(default)]
    pub aliases: Vec<String>,
}

/// A file whose tokens with a given prefix must all be registered.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq, Default)]
pub struct Watch {
    /// Path relative to the scan root.
    pub path: String,
    /// The token prefix, e.g. `GS-` or `factory.`.
    pub prefix: String,
    /// One of [`TAILS`]: `digits` takes `[0-9]+`, `subject` takes a dotted subject.
    pub tail: String,
    /// Tokens that carry the prefix and are not primitives (a file name, an API group).
    #[serde(default)]
    pub ignore: Vec<String>,
}

/// A markdown table whose first column must list exactly the registered names.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq, Default)]
pub struct Table {
    /// Path relative to the scan root.
    pub path: String,
    /// The `## ` heading text the table sits under.
    pub heading: String,
}

/// The whole registry.
#[derive(DeriveTataraDomain, Serialize, Deserialize, Debug, Clone, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
#[tatara(keyword = "defprimitives")]
pub struct Primitives {
    /// ISO date the registry was last measured against the corpus.
    pub measured_on: String,
    /// One row per primitive.
    #[serde(default)]
    pub primitives: Vec<Primitive>,
    /// Files whose prefixed tokens must be registered.
    #[serde(default)]
    pub watches: Vec<Watch>,
    /// Documents whose registry table must agree with this registry.
    #[serde(default)]
    pub tables: Vec<Table>,
}

/// One gating finding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Finding {
    /// One folded name claimed by more than one entry.
    NameTwice { name: String, entries: Vec<String> },
    /// One folded meaning claimed by more than one entry.
    MeaningTwice {
        meaning: String,
        entries: Vec<String>,
    },
    /// A closed field outside its set, or an empty required field.
    BadField {
        entry: String,
        field: &'static str,
        value: String,
        legal: String,
    },
    /// A watched token no entry covers.
    Unregistered { token: String, path: String },
    /// A table row with no registry entry.
    TableExtra { name: String, path: String },
    /// A registry entry the table does not list.
    TableMissing { name: String, path: String },
}

impl std::fmt::Display for Finding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NameTwice { name, entries } => write!(
                f,
                "`{name}` is claimed by {} entries ({}): one name, one thing",
                entries.len(),
                entries.join(", ")
            ),
            Self::MeaningTwice { meaning, entries } => write!(
                f,
                "meaning `{meaning}` is claimed by {} entries ({}): one meaning, one name; merge them",
                entries.len(),
                entries.join(", ")
            ),
            Self::BadField { entry, field, value, legal } => write!(
                f,
                "`{entry}` has :{field} `{value}`; legal: {legal}"
            ),
            Self::Unregistered { token, path } => write!(
                f,
                "`{token}` in {path} is a factory primitive with no registry entry: register it before it ships"
            ),
            Self::TableExtra { name, path } => write!(
                f,
                "{path} lists `{name}`, which the registry does not hold"
            ),
            Self::TableMissing { name, path } => write!(
                f,
                "the registry holds `{name}`, which the table in {path} does not list"
            ),
        }
    }
}

/// The outcome of one run: findings, plus which watched files were read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Report {
    /// Gating findings, in a stable order.
    pub findings: Vec<Finding>,
    /// Watched files and tables that were read.
    pub read: Vec<String>,
    /// Watched files and tables that were absent under the root.
    pub unevaluated: Vec<String>,
}

impl Primitives {
    /// Parse a registry from tatara-lisp source.
    ///
    /// # Errors
    /// A reader or compile error from tatara-lisp.
    pub fn from_lisp(src: &str) -> Result<Self, tatara_lisp::LispError> {
        use tatara_lisp::domain::TataraDomain;
        let forms = tatara_lisp::read(src)?;
        let first = forms
            .first()
            .ok_or_else(|| tatara_lisp::LispError::Compile {
                form: "defprimitives".into(),
                message: "empty registry".into(),
            })?;
        Self::compile_from_sexp(first)
    }

    /// Every folded name and alias, mapped to the entries that claim it.
    #[must_use]
    pub fn claims(&self) -> BTreeMap<String, Vec<String>> {
        let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for p in &self.primitives {
            let mut mine: BTreeSet<String> = BTreeSet::new();
            mine.insert(key(&p.name));
            mine.extend(p.aliases.iter().map(|a| key(a)));
            for k in mine.into_iter().filter(|k| !k.is_empty()) {
                out.entry(k).or_default().push(p.name.clone());
            }
        }
        out
    }

    /// The rules that read only the registry itself.
    #[must_use]
    pub fn check_registry(&self) -> Vec<Finding> {
        let mut out = Vec::new();
        for (name, entries) in self.claims() {
            if entries.len() > 1 {
                out.push(Finding::NameTwice { name, entries });
            }
        }
        let mut meanings: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for p in &self.primitives {
            meanings
                .entry(key(&p.meaning))
                .or_default()
                .push(p.name.clone());
        }
        for (meaning, entries) in meanings {
            if entries.len() > 1 {
                out.push(Finding::MeaningTwice { meaning, entries });
            }
        }
        for p in &self.primitives {
            let closed: [(&'static str, &str, &[&str]); 2] = [
                ("department", &p.department, &DEPARTMENTS),
                ("status", &p.status, &STATUSES),
            ];
            for (field, value, legal) in closed {
                if !legal.contains(&value) {
                    out.push(Finding::BadField {
                        entry: p.name.clone(),
                        field,
                        value: value.to_string(),
                        legal: legal.join(" | "),
                    });
                }
            }
            let required: [(&'static str, &str); 3] = [
                ("name", &p.name),
                ("meaning", &p.meaning),
                ("gloss", &p.gloss),
            ];
            for (field, value) in required {
                if value.trim().is_empty() {
                    out.push(Finding::BadField {
                        entry: p.name.clone(),
                        field,
                        value: String::new(),
                        legal: "non-empty".into(),
                    });
                }
            }
        }
        for w in &self.watches {
            if !TAILS.contains(&w.tail.as_str()) {
                out.push(Finding::BadField {
                    entry: w.path.clone(),
                    field: "tail",
                    value: w.tail.clone(),
                    legal: TAILS.join(" | "),
                });
            }
        }
        out
    }

    /// True when a registered name or alias covers `token` under `watch`.
    #[must_use]
    pub fn covers(&self, watch: &Watch, token: &str) -> bool {
        let t = key(token);
        let claims = self.claims();
        if claims.contains_key(&t) {
            return true;
        }
        if watch.tail != "subject" {
            return false;
        }
        let prefix = key(&watch.prefix);
        claims.keys().any(|k| {
            k.starts_with(&prefix)
                && k.len() > prefix.len()
                && t.len() > k.len()
                && t.starts_with(k.as_str())
                && t.as_bytes()[k.len()] == b'.'
        })
    }

    /// Run every rule against files under `root`.
    ///
    /// # Errors
    /// A watched path that exists and cannot be read.
    pub fn check(&self, root: &Path) -> std::io::Result<Report> {
        let mut r = Report {
            findings: self.check_registry(),
            ..Report::default()
        };
        let mut unregistered: BTreeSet<(String, String)> = BTreeSet::new();
        for w in &self.watches {
            let p = root.join(&w.path);
            if !p.is_file() {
                r.unevaluated.push(w.path.clone());
                continue;
            }
            let text = std::fs::read_to_string(&p)?;
            r.read.push(w.path.clone());
            let ignore: BTreeSet<String> = w.ignore.iter().map(|i| key(i)).collect();
            for token in tokens(&text, &w.prefix, &w.tail) {
                if !ignore.contains(&key(&token)) && !self.covers(w, &token) {
                    unregistered.insert((token, w.path.clone()));
                }
            }
        }
        r.findings.extend(
            unregistered
                .into_iter()
                .map(|(token, path)| Finding::Unregistered { token, path }),
        );
        for t in &self.tables {
            let p = root.join(&t.path);
            if !p.is_file() {
                r.unevaluated.push(t.path.clone());
                continue;
            }
            let text = std::fs::read_to_string(&p)?;
            r.read.push(t.path.clone());
            let listed: BTreeSet<String> = table_names(&text, &t.heading).into_iter().collect();
            let held: BTreeSet<String> = self.primitives.iter().map(|p| p.name.clone()).collect();
            for name in listed.difference(&held) {
                r.findings.push(Finding::TableExtra {
                    name: name.clone(),
                    path: t.path.clone(),
                });
            }
            for name in held.difference(&listed) {
                r.findings.push(Finding::TableMissing {
                    name: name.clone(),
                    path: t.path.clone(),
                });
            }
        }
        Ok(r)
    }
}

/// Every token in `text` that starts with `prefix` at a word boundary.
///
/// `digits` takes `prefix[0-9]+`. `subject` takes `prefix[A-Za-z0-9_.-]*`
/// with trailing dots and hyphens trimmed, and keeps it only when something
/// follows the prefix, so a wildcard stream filter (`factory.>`) is not a token.
#[must_use]
pub fn tokens(text: &str, prefix: &str, tail: &str) -> Vec<String> {
    let mut out = Vec::new();
    if prefix.is_empty() {
        return out;
    }
    let bytes = text.as_bytes();
    let mut at = 0;
    while let Some(i) = text[at..].find(prefix) {
        let start = at + i;
        at = start + prefix.len();
        let joined = start > 0 && {
            let b = bytes[start - 1];
            b.is_ascii_alphanumeric()
                || matches!(b, b'_' | b'-')
                || (tail != "digits" && matches!(b, b'.' | b'/'))
        };
        if joined {
            continue;
        }
        let rest = &text[at..];
        let body: String = match tail {
            "digits" => rest.chars().take_while(char::is_ascii_digit).collect(),
            _ => rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
                .collect::<String>()
                .trim_end_matches(['.', '-'])
                .to_string(),
        };
        if !body.is_empty() {
            out.push(format!("{prefix}{body}"));
        }
    }
    out
}

/// The backticked first-cell names of every table row under `## <heading>`.
#[must_use]
pub fn table_names(text: &str, heading: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut inside = false;
    for line in text.lines() {
        if let Some(h) = line.strip_prefix("## ") {
            let bare = h
                .trim()
                .trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ' ');
            inside = bare == heading.trim();
            continue;
        }
        if !inside {
            continue;
        }
        let Some(row) = line.trim().strip_prefix('|') else {
            continue;
        };
        let cell = row.split('|').next().unwrap_or("").trim();
        if cell.starts_with("---") {
            continue;
        }
        if let Some(name) = cell.strip_prefix('`').and_then(|c| c.split('`').next()) {
            if !name.is_empty() {
                out.push(name.to_string());
            }
        }
    }
    out
}
