//! The PRIMITIVE-NAME namespace — the same census, one level up.
//!
//! # Why this module is here and not in a new crate
//!
//! This crate's engine was never keyword-specific and nobody had noticed.
//! [`collisions`](crate::collisions) and [`trespasses`](crate::trespasses) read
//! exactly one field of a [`Declaration`](crate::Declaration) — the claimed
//! word. Everything else about them is namespace-agnostic. The only
//! keyword-shaped code in the crate is [`scan`](crate::scan), which greps
//! `#[tatara(keyword = "…")]` out of `.rs` files.
//!
//! So a second namespace costs a scanner, not a tool. This module is that
//! scanner, for the namespace one level above `(def…)` keywords: the fleet's
//! **primitive names** — `eclusa`, `magma`, `bancada`, `ceu`.
//!
//! # The failure that produced it (measured 2026-08-08)
//!
//! `bancada` was minted as a node name while already registered to banken's
//! `(defbancada)` session domain. Three independent surfaces each said "free":
//!
//! 1. **The vocabulary table is not the index.** 34 of 82 single-token minted names
//!    had a row — 41%. A clean grep of the registry proves nothing, because the
//!    registry is a lagging subset of the corpus.
//! 2. **The naming-family table said the word was UNTAKEN.** It sat in Craft/Making
//!    匠's *Room to grow* column while the vocabulary table registered it. Two surfaces
//!    disagreed, and the one an author consults when picking a word was the
//!    wrong one. [`stale_reservations`] is that check.
//! 3. **The obvious sweep returns a silent zero.** `~/code/github/pleme-io` is
//!    itself a git repo whose `.gitignore` is `*` with a handful of exceptions,
//!    so `rg` at the fleet root reads those few files rather than ~992 repos —
//!    and prints nothing, which is indistinguishable from "free". This scanner
//!    walks the tree directly and never consults an ignore file.
//!
//! # What a machine can and cannot decide
//!
//! Gateable, because they are set arithmetic: a name claimed twice; a doc with
//! no registry row; a registry row naming nothing; a reservation that is
//! already taken.
//!
//! **Not gateable: adjacent SENSE.** `bancada`-the-machine and
//! `bancada`-the-session collided on *meaning*, and no lint proves two glosses
//! differ without ML, which is doctrine-banned. That judgement stays with the
//! human at the naming skill's step 6. This module deliberately does not
//! pretend otherwise.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::Declaration;

/// Fold a word to its comparison key: lowercase, diacritics stripped.
///
/// Load-bearing, not cosmetic. The fleet's own surfaces disagree on accents —
/// the registry row is `alfândega` while the doc's filename is `ALFANDEGA`, and
/// `mutirao` finds 2 mentions where `mutirão` finds 12. A comparison that
/// respects diacritics reports two free words where one taken word exists.
#[must_use]
pub fn fold(s: &str) -> String {
    s.chars()
        .flat_map(|c| match c {
            'á' | 'à' | 'â' | 'ã' | 'ä' | 'Á' | 'À' | 'Â' | 'Ã' | 'Ä' => vec!['a'],
            'é' | 'è' | 'ê' | 'ë' | 'É' | 'È' | 'Ê' | 'Ë' => vec!['e'],
            'í' | 'ì' | 'î' | 'ï' | 'Í' | 'Ì' | 'Î' | 'Ï' => vec!['i'],
            'ó' | 'ò' | 'ô' | 'õ' | 'ö' | 'Ó' | 'Ò' | 'Ô' | 'Õ' | 'Ö' => vec!['o'],
            'ú' | 'ù' | 'û' | 'ü' | 'Ú' | 'Ù' | 'Û' | 'Ü' => vec!['u'],
            'ç' | 'Ç' => vec!['c'],
            'ñ' | 'Ñ' => vec!['n'],
            other => other.to_lowercase().collect(),
        })
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
        .collect()
}

/// Where a name was found. The provenance that makes a verdict checkable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Surface {
    /// A directory under the org root — a repo, whether or not any doc knows.
    Repo,
    /// A `<NAME>.md` filename in the docs directory. Often the real name-of-record.
    DesignDoc,
    /// A per-word gloss row in the vocabulary table's **`## Naming`** section — the
    /// name-of-record. This, and only this, is what "registered" means.
    Registry,
    /// A bolded row in any OTHER section of the vocabulary table.
    ///
    /// Measured 2026-08-08: 336 bolded rows, of which 40 are in `## Naming`.
    /// The other ~296 are types, concepts and English terms (`HelmRelease`,
    /// `typescape`, `spot`). They claim the word — so they block a minter —
    /// but they are not a name registration, and conflating the two is what
    /// made the first run of this tool report 209 "registered" names.
    Term,
    /// A word listed as a MEMBER of a family in the naming-family table.
    FamilyMember,
    /// A word parked in a family's *Room to grow* column. RESERVED, not free.
    RoomToGrow,
}

impl Surface {
    /// Does presence here mean the word is claimed by a real thing?
    ///
    /// `RoomToGrow` is the interesting `false`: it is a promise about the
    /// future, so it must block a *minter* without counting as a *thing*.
    #[must_use]
    pub const fn is_a_thing(self) -> bool {
        !matches!(self, Self::RoomToGrow)
    }
}

/// Everything the corpus says about names, gathered once.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Corpus {
    /// Folded word → the surfaces it appears on, with raw spelling preserved.
    pub sightings: BTreeMap<String, BTreeSet<(Surface, String)>>,
}

impl Corpus {
    /// Record one sighting.
    ///
    /// **An empty word is refused here, at the one place every extractor passes
    /// through.** Measured 2026-08-17: a repository's `naming-gate` was red
    /// on a violation whose subject was the empty string —
    ///
    /// ```text
    /// `` is advertised as untaken in a family's Room-to-grow column but is
    ///    already claimed by [Term, FamilyMember] — move it into Members
    /// ```
    ///
    /// — which names a remediation nobody can perform: an empty name cannot be
    /// moved into Members. A violation whose subject is empty is never actionable, and
    /// emitting one turns a real gate into noise readers learn to skip, which is
    /// how a gate ends up deleted.
    ///
    /// The guard is HERE rather than at each report site for a reason. Four
    /// causes were ruled out while hunting the producer —
    /// [`names_in_naming_families`]'s `backticked` already filters empties, the
    /// corpus-health table is out of scope because column indices reset on any
    /// non-table line, no malformed `****` cell exists in either document, and
    /// the other violation in that run was a genuine (since-fixed) mistake — so
    /// the exact producer is still unidentified. A guard at the *boundary* does
    /// not depend on knowing which extractor misbehaves: it makes an empty name
    /// unrepresentable in the corpus, so every downstream report is covered by
    /// construction, including ones written later.
    ///
    /// Refusing on the FOLDED value, not the raw one, is deliberate: a
    /// whitespace-only word folds to empty, and it is just as unactionable.
    pub fn see(&mut self, word: &str, surface: Surface, raw: &str) {
        let folded = fold(word);
        if folded.is_empty() {
            return;
        }
        self.sightings
            .entry(folded)
            .or_default()
            .insert((surface, raw.to_string()));
    }

    /// Surfaces a folded word appears on.
    #[must_use]
    pub fn surfaces(&self, word: &str) -> BTreeSet<Surface> {
        self.sightings
            .get(&fold(word))
            .map(|s| s.iter().map(|(sf, _)| *sf).collect())
            .unwrap_or_default()
    }

    /// Is this word free to mint? The question step 4 actually asks.
    ///
    /// A word parked in *Room to grow* is NOT free — that is the whole point of
    /// the column, and treating it as free is how a family's growth reserve
    /// gets spent on an unrelated primitive.
    #[must_use]
    pub fn is_free(&self, word: &str) -> bool {
        !self.sightings.contains_key(&fold(word))
    }

    /// Every declaration, so the shared engine can run over this namespace too.
    ///
    /// This is the payoff: [`crate::collisions`] and [`crate::trespasses`] need
    /// no change to police primitive names.
    #[must_use]
    pub fn declarations(&self) -> Vec<Declaration> {
        let mut out: Vec<Declaration> = self
            .sightings
            .iter()
            .flat_map(|(word, seen)| {
                seen.iter().map(move |(surface, raw)| Declaration {
                    keyword: word.clone(),
                    path: Path::new(&format!("{surface:?}")).join(raw),
                    line: 0,
                })
            })
            .collect();
        out.sort();
        out
    }
}

/// A word a family still advertises as available that something already holds.
///
/// **This is the check that would have prevented the 2026-08-08 rename.**
/// `bancada` sat in Craft/Making 匠's *Room to grow* column while
/// the vocabulary table registered it to banken. An author consulting the family
/// table — the correct place to look for an untaken word — got a false
/// all-clear from the registry's own pages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaleReservation {
    pub word: String,
    /// The surfaces that prove it is taken.
    pub claimed_by: Vec<Surface>,
}

/// Words advertised as untaken that are already claimed.
#[must_use]
pub fn stale_reservations(c: &Corpus) -> Vec<StaleReservation> {
    c.sightings
        .iter()
        .filter_map(|(word, seen)| {
            let surfaces: BTreeSet<Surface> = seen.iter().map(|(s, _)| *s).collect();
            if !surfaces.contains(&Surface::RoomToGrow) {
                return None;
            }
            let claimed: Vec<Surface> = surfaces
                .iter()
                .copied()
                .filter(|s| s.is_a_thing())
                .collect();
            (!claimed.is_empty()).then(|| StaleReservation {
                word: word.clone(),
                claimed_by: claimed,
            })
        })
        .collect()
}

/// A design doc with no `## Naming` row — the backfill queue.
///
/// **The denominator is design docs, not minted names, and the difference is
/// not a rounding.** Whether a doc called `build` or `mirage` names a *minted
/// primitive* or states a *concept* is a judgement no lint can make without
/// classifying words, so this counts the decidable thing and says which one it
/// counted. Repos are deliberately excluded for the same reason at larger
/// scale: 992 directories are mostly generated providers and vendor mirrors,
/// and demanding a naming row for `akeyless-go-sdk` would bury the real queue.
///
/// Advisory by construction — see `run_names`. A gate on this number would be
/// a gate on that judgement call.
#[must_use]
pub fn unregistered(c: &Corpus) -> Vec<String> {
    c.sightings
        .iter()
        .filter(|(_, seen)| {
            let s: BTreeSet<Surface> = seen.iter().map(|(sf, _)| *sf).collect();
            !s.contains(&Surface::Registry) && s.contains(&Surface::DesignDoc)
        })
        .map(|(w, _)| w.clone())
        .collect()
}

/// A name the docs treat as real that names nothing — *free but poisoned*.
///
/// `camelot-incept` is cited by two documents as an existing repo. It does not
/// exist (`gh` resolves nothing, control-tested against a private repo that
/// does). The word is therefore unusable-by-confusion while protecting nothing.
/// `fiada` was briefly this too: minted into a `references:` edge before it
/// named anything.
#[must_use]
pub fn phantoms(c: &Corpus) -> Vec<String> {
    c.sightings
        .iter()
        .filter(|(_, seen)| {
            let s: BTreeSet<Surface> = seen.iter().map(|(sf, _)| *sf).collect();
            // Named by a family or the naming registry, with nothing behind it.
            // `Term` counts as something: a type defined in the glossary is a
            // real referent even with no repo and no doc of its own.
            (s.contains(&Surface::Registry) || s.contains(&Surface::FamilyMember))
                && !s.contains(&Surface::DesignDoc)
                && !s.contains(&Surface::Repo)
                && !s.contains(&Surface::Term)
        })
        .map(|(w, _)| w.clone())
        .collect()
}

/// The `references:` list of each bolded vocabulary row, keyed by folded word.
///
/// The row body carries `` `references:` a, b, c `` terminated by a period, an
/// em-dash or the row's end. Tokens are single words; multi-word tails and
/// empty tokens are dropped. A row without a `references:` marker, or with the
/// marker and no tokens, does not appear: an empty list reserves nothing.
/// [`marked_rows`] is the set that carries the marker at all.
#[must_use]
pub fn references_by_row(src: &str) -> BTreeMap<String, Vec<String>> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for line in src.lines() {
        let Some(rest) = line.trim_start().strip_prefix("| **") else {
            continue;
        };
        let Some((word, _)) = rest.split_once("**") else {
            continue;
        };
        let word = word.split('(').next().unwrap_or(word).trim();
        if word.is_empty() || word.contains(' ') {
            continue;
        }
        let Some(at) = line.find("`references:`") else {
            continue;
        };
        let tail = &line[at + "`references:`".len()..];
        // The list ends at the first sentence period, em-dash or row edge —
        // whatever follows is prose about the edges, not more edges.
        let list = tail.split(['.', '—', '|']).next().unwrap_or_default();
        let refs: Vec<String> = list
            .split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty() && !t.contains(' '))
            .map(str::to_string)
            .collect();
        if !refs.is_empty() {
            out.entry(fold(word)).or_default().extend(refs);
        }
    }
    out
}

/// Every bolded vocabulary row that carries a `references:` marker, folded,
/// including a marker with no tokens (`references:` — none). Such a row
/// declares zero edges, so the reverse leg of [`edge_mirror`] still reads its
/// Bluefile needs.
#[must_use]
pub fn marked_rows(src: &str) -> BTreeSet<String> {
    src.lines()
        .filter(|l| l.contains("`references:`"))
        .filter_map(|l| l.trim_start().strip_prefix("| **"))
        .filter_map(|rest| rest.split_once("**").map(|(w, _)| w))
        .map(|w| w.split('(').next().unwrap_or(w).trim())
        .filter(|w| !w.is_empty() && !w.contains(' '))
        .map(fold)
        .collect()
}

/// Every dependency name a bidama repo's `Bluefile`s declare, folded.
///
/// Walks `<root>/bidama-<word>/` for files named `Bluefile` (the root one and
/// any nested level's) and collects the first quoted token of each `needs(`
/// line — the dependency's package name, per AUTHORING's "one literal
/// `needs(...)` per dependency". A repo with no Bluefile yields nothing, which
/// the caller treats as "not a bidama package" by checking the directory first.
fn needs_of_repo(root: &Path, word: &str) -> Vec<String> {
    let repo = root.join(format!("bidama-{}", fold(word)));
    let mut out = Vec::new();
    let mut stack = vec![repo];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            return out;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if entry.file_name() == "Bluefile" {
                if let Ok(src) = std::fs::read_to_string(&path) {
                    for line in src.lines() {
                        let t = line.trim_start();
                        if !t.starts_with("needs(") {
                            continue;
                        }
                        let mut rest = &t["needs(".len()..];
                        while let Some(open) = rest.find('"') {
                            rest = &rest[open + 1..];
                            let Some(close) = rest.find('"') else { break };
                            let name = &rest[..close];
                            rest = &rest[close + 1..];
                            if !name.is_empty() {
                                out.push(fold(name));
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// One edge-mirror disagreement: a semantic edge with no build edge, or a
/// build edge to a registered name with no semantic edge. The message is the
/// remediation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EdgeMirror {
    pub word: String,
    pub detail: String,
}

/// The ontology's mirror law, checked: `references:` edges and Bluefile
/// `needs` edges name the same relationships.
///
/// Scoped to words that ARE bidama packages, in both directions:
/// - a `references:` name that has its own `bidama-<name>` repo must appear in
///   the word's `needs` — citing a dependency you do not declare is drift;
/// - a `needs` entry that is itself a REGISTERED name (a `## Naming` row, per
///   the corpus) must appear in the word's `references` — declaring a
///   dependency on a named primitive without the semantic edge is drift.
///
/// `needs` entries that are not registered names (plain library bidamas like
/// `retsu`) are skipped on the reverse leg: a mechanical dep with no registry
/// row has no semantic edge to forget. **Tier: corpus-caught** — the tool
/// reads two files and does set arithmetic; nothing here is compile-time.
///
/// # Errors
/// Propagates filesystem errors from reading the vocabulary table.
pub fn edge_mirror(
    root: &Path,
    corpus: &Corpus,
    vocabulary_src: &str,
) -> std::io::Result<Vec<EdgeMirror>> {
    let mut out = Vec::new();
    let mut rows = references_by_row(vocabulary_src);
    for word in marked_rows(vocabulary_src) {
        rows.entry(word).or_default();
    }
    for (word, refs) in rows {
        if !root.join(format!("bidama-{word}")).is_dir() {
            continue;
        }
        let needs = needs_of_repo(root, &word);
        for r in &refs {
            let fr = fold(r);
            if root.join(format!("bidama-{fr}")).is_dir() && !needs.contains(&fr) {
                out.push(EdgeMirror {
                    word: word.clone(),
                    detail: format!(
                        "references `{r}`, which has a bidama repo, but no Bluefile \
                         needs it — declare the dependency or drop the edge"
                    ),
                });
            }
        }
        for n in &needs {
            let registered = corpus
                .sightings
                .get(n)
                .is_some_and(|s| s.iter().any(|(sf, _)| *sf == Surface::Registry));
            if registered && !refs.iter().any(|r| fold(r) == *n) {
                out.push(EdgeMirror {
                    word: word.clone(),
                    detail: format!(
                        "needs `{n}`, a registered name, but its `references:` list \
                         does not name it — add the semantic edge"
                    ),
                });
            }
        }
    }
    Ok(out)
}

/// Registered names with no family: `## Naming` rows that no family's Members
/// cell holds. The ontology's orphan check, reported as a ratcheted count —
/// the registry predates the family table, so the honest gate is a cap that
/// only falls, never a demand for zero on day one.
#[must_use]
pub fn orphan_words(corpus: &Corpus) -> Vec<String> {
    corpus
        .sightings
        .iter()
        .filter(|(_, seen)| {
            let s: BTreeSet<Surface> = seen.iter().map(|(sf, _)| *sf).collect();
            s.contains(&Surface::Registry) && !s.contains(&Surface::FamilyMember)
        })
        .map(|(w, _)| w.clone())
        .collect()
}

// ── The scanners ───────────────────────────────────────────────────
//
// Parsing is PURE over `&str` and the directory walk is thin, so every
// interesting case is testable without a filesystem — the same seam the
// TYPED-SPEC triplet asks for.

/// Bolded first-cell names from the vocabulary table, tagged by section.
///
/// Matches `| **word** | …`. Trailing parenthetical glosses are dropped, so
/// `| **banken** (番犬) |` yields `banken`. A row inside `## Naming` is a
/// [`Surface::Registry`] entry; anywhere else it is a [`Surface::Term`].
///
/// Two kinds of row are dropped as prose, not names:
/// multi-word terms, and **capitalized** ones. `## Naming` mixes per-word
/// glosses (`terreiro`, `saguão`) with meta-rows *about* naming (`Naming law`,
/// `Mnemonic law`, `Hebrew (akeyless-facing) names`) — and that last one is
/// why capitalization has to be checked after the paren is stripped, since it
/// otherwise reduces to the single token `Hebrew`.
#[must_use]
pub fn names_in_vocabulary(src: &str) -> Vec<(String, Surface)> {
    let mut section_is_naming = false;
    let mut out = Vec::new();
    for line in src.lines() {
        if let Some(h) = line.strip_prefix("## ") {
            section_is_naming = h.trim() == "Naming";
            continue;
        }
        let Some(rest) = line.trim_start().strip_prefix("| **") else {
            continue;
        };
        let Some((word, _)) = rest.split_once("**") else {
            continue;
        };
        let word = word.split('(').next().unwrap_or(word).trim();
        if word.is_empty() || word.contains(' ') {
            continue;
        }
        if word.chars().next().is_some_and(char::is_uppercase) {
            continue;
        }
        out.push((
            word.to_string(),
            if section_is_naming {
                Surface::Registry
            } else {
                Surface::Term
            },
        ));
    }
    out
}

/// Backticked words from the naming-family table, tagged by column.
///
/// **Columns bind by HEADER NAME, never by position.** The naming doc holds more
/// than one four-column table, and the law table
/// (`| Language | Layer | The word denotes… | Examples |`) has *shipped
/// examples* exactly where the family table has *Room to grow*. Reading by
/// index made all nineteen of the first live run's stale-reservation findings
/// false positives — `mado`, `tatara`, `shikumi` and friends reported as
/// unclaimed reserves because they are cited as examples of Japanese naming.
/// Binding by header also means a reordered column cannot silently invert the
/// claimed/free verdict, which is the same failure with a slower fuse.
///
/// Over-collecting from Members is harmless — those words ARE taken. And a
/// word annotated *rejected, do not re-propose* in the Room-to-grow cell is
/// deliberately still collected: rejected is not free either, so `is_free`
/// should keep returning false for it.
#[must_use]
pub fn names_in_naming_families(src: &str) -> Vec<(String, Surface)> {
    let mut out = Vec::new();
    // Column indices for the table currently being read; None outside one.
    let mut members: Option<usize> = None;
    let mut room: Option<usize> = None;

    for line in src.lines() {
        let t = line.trim_start();
        if !t.starts_with('|') {
            // Any non-table line ends the table's scope.
            members = None;
            room = None;
            continue;
        }
        let cells: Vec<&str> = t.split('|').collect();

        // A header row names its columns; adopt it and move on.
        let header_members = cells.iter().position(|c| c.trim().starts_with("Members"));
        let header_room = cells
            .iter()
            .position(|c| c.trim().starts_with("Room to grow"));
        if header_members.is_some() || header_room.is_some() {
            members = header_members;
            room = header_room;
            continue;
        }
        if t.starts_with("|---") || t.starts_with("| ---") {
            continue;
        }

        if let Some(cell) = members.and_then(|i| cells.get(i)) {
            out.extend(
                backticked(cell)
                    .into_iter()
                    .map(|(w, _)| (w, Surface::FamilyMember)),
            );
        }
        // A RESERVATION is a backticked word carrying a parenthetical gloss —
        // `kanna` (plane), `alicerce` (foundation footing). That convention
        // holds in every cell, and it is the only thing separating a reserve
        // from a word the cell merely mentions in prose: the Craft cell
        // explains that "an oficina is the room that CONTAINS a `bancada`",
        // which reserves nothing. Reading those as reserves is what made
        // `bancada` report as a stale reservation after it was already fixed.
        //
        // Dropping them is safe in BOTH directions, which is why this is not a
        // precision-for-recall trade: a word mentioned only in prose is not
        // reserved, so `is_free` returning true for it is the right answer.
        if let Some(cell) = room.and_then(|i| cells.get(i)) {
            out.extend(
                backticked(cell)
                    .into_iter()
                    .filter(|(_, glossed)| *glossed)
                    .map(|(w, _)| (w, Surface::RoomToGrow)),
            );
        }
    }
    out
}

/// Every `` `word` `` in a cell, with whether a parenthetical gloss follows it.
fn backticked(cell: &str) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    let mut rest = cell;
    while let Some(open) = rest.find('`') {
        rest = &rest[open + 1..];
        let Some(close) = rest.find('`') else { break };
        let word = &rest[..close];
        rest = &rest[close + 1..];
        let glossed = rest.trim_start().starts_with('(');
        // A family cell also backticks paths and prose fragments; a name is one
        // token with no path separator and no spaces.
        if !word.is_empty()
            && !word.contains(' ')
            && !word.contains('/')
            && !word.contains('.')
            // A bare number is a commit or a count cited in prose, never a
            // name — `9854099` reached the advisory list this way.
            && !word.chars().all(|c| c.is_ascii_digit())
            && word.chars().all(|c| c.is_alphanumeric() || "-_áàâãéêíóôõúüçñ".contains(c))
        {
            out.push((word.to_string(), glossed));
        }
    }
    out
}

/// Every `pleme-io/<name>` a document cites **as a repo**.
///
/// The citation asserts a repo exists, and that is checkable. Four shapes are
/// excluded because they are not repo citations, each measured against the
/// live corpus rather than guessed:
///
/// - **An OCI image path.** `ghcr.io/pleme-io/mysql` names an image in the
///   org's registry, not a repository. Four findings in one environment doc were this.
/// - **A truncated placeholder.** `pleme-io/crossplane-<provider>` stops at the
///   `<`, leaving a trailing hyphen. Six findings, all of that shape.
/// - **A capital letter.** Repo names here are lowercase, so `pleme-io/CLAUDE`
///   (really `CLAUDE.md`), `pleme-io/Camelot-owned` (prose) and
///   `pleme-io/${V}-go` (a template) are not citations.
/// - **Digits alone.** A commit-adjacent number, never a name.
///
/// `github:pleme-io/checkout` deliberately survives all four — it is a flake
/// input naming a repo that does not exist, which is exactly the finding.
#[must_use]
pub fn cited_repos(src: &str) -> Vec<String> {
    const MARKER: &str = "pleme-io/";
    let mut out = Vec::new();
    let mut at = 0usize;
    while let Some(i) = src[at..].find(MARKER) {
        let start = at + i;
        at = start + MARKER.len();
        // An OCI reference: the host immediately precedes the org segment.
        let before = &src[..start];
        if ["ghcr.io/", "docker.io/", "quay.io/", "registry.io/"]
            .iter()
            .any(|h| before.ends_with(h))
            || before.ends_with(".amazonaws.com/")
        {
            continue;
        }
        let name: String = src[at..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        if name.is_empty()
            || name.ends_with('-')
            || name.chars().any(|c| c.is_ascii_uppercase())
            || name.chars().all(|c| c.is_ascii_digit())
        {
            continue;
        }
        at += name.len();
        out.push(name);
    }
    out.sort();
    out.dedup();
    out
}

/// Every `github.com/pleme-io/<name>` a document **links** to.
///
/// The sharper sibling of [`cited_repos`], and the one worth gating at zero.
/// A bare `pleme-io/x` in prose may be a proposal — 49 of the corpus's 51
/// citations are that, and a plan document naming repos it intends to create
/// is not lying. **A link is different: it resolves or it 404s.**
///
/// Fenced code blocks are skipped, because a URL inside an example manifest is
/// illustrative, not a reference. That exclusion is not hypothetical — it is
/// the difference between the corpus's two apparent dead links and its one
/// real one: one doc's is a `gitRepository.url` inside a sample
/// `ArchitectureGem` YAML.
#[must_use]
pub fn linked_repos(src: &str) -> Vec<String> {
    const MARKER: &str = "github.com/pleme-io/";
    let mut out = Vec::new();
    let mut in_fence = false;
    for line in src.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let mut at = 0usize;
        while let Some(i) = line[at..].find(MARKER) {
            at += i + MARKER.len();
            let name: String = line[at..]
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
                .collect();
            if !name.is_empty()
                && !name.ends_with('-')
                && !name.chars().any(|c| c.is_ascii_uppercase())
                && !name.chars().all(|c| c.is_ascii_digit())
            {
                out.push(name);
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Where the naming registry lives.
///
/// Every location is configuration, and none has a default: the registry is a
/// set of documents the operator keeps somewhere, and this tool cannot know
/// where. A location that is unset, or set to a path that does not exist,
/// turns off only the rules that read it, and [`Registry::notices`] says so in
/// one plain line each. The repo-directory scan of `--root` needs none of
/// them and always runs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Registry {
    /// A directory of design documents. Each `<NAME>.md` filename is a name of
    /// record, and the bodies are scanned for repo citations and links.
    pub docs: Option<PathBuf>,
    /// The vocabulary table: rows whose first cell is a bolded word, with a
    /// `## Naming` section of per-word gloss rows.
    pub vocabulary: Option<PathBuf>,
    /// The naming-family table: one row per family, with `Members` and
    /// `Room to grow` columns.
    pub families: Option<PathBuf>,
    /// The factory-primitive registry: one `(defprimitives …)` form.
    pub primitives: Option<PathBuf>,
}

/// One configurable location: its flag, its environment variable, what it
/// holds, and the rules that are off without it.
struct Location {
    flag: &'static str,
    env: &'static str,
    holds: &'static str,
    rules: &'static str,
}

const DOCS: Location = Location {
    flag: "--docs",
    env: "TATARA_KEYWORDS_DOCS",
    holds: "a directory of <NAME>.md design documents",
    rules: "design-doc names, the dead-link rule and the phantom-repo rule are off",
};
const VOCABULARY: Location = Location {
    flag: "--vocabulary",
    env: "TATARA_KEYWORDS_VOCABULARY",
    holds: "a vocabulary table with a `## Naming` section",
    rules: "registry rows and the one-word-two-rows rule are off",
};
const PRIMITIVES: Location = Location {
    flag: "--primitives",
    env: "TATARA_KEYWORDS_PRIMITIVES",
    holds: "a `(defprimitives …)` factory-primitive registry",
    rules: "the factory-primitive rules are off",
};
const FAMILIES: Location = Location {
    flag: "--families",
    env: "TATARA_KEYWORDS_FAMILIES",
    holds: "a naming-family table with Members and Room to grow columns",
    rules: "family members and the stale-reservation rule are off",
};

impl Registry {
    /// The command-line flags that configure the registry, in the order
    /// [`Registry::resolve`] reads them.
    pub const FLAGS: [&'static str; 4] =
        [DOCS.flag, VOCABULARY.flag, FAMILIES.flag, PRIMITIVES.flag];

    /// Resolve every location from a flag lookup and an environment lookup.
    ///
    /// The flag wins over the environment. An empty value is the same as an
    /// unset one, so `VAR=` cannot switch a rule on with a path of `""`.
    #[must_use]
    pub fn resolve(
        flag: impl Fn(&str) -> Option<String>,
        env: impl Fn(&str) -> Option<String>,
    ) -> Self {
        let pick = |l: &Location| {
            flag(l.flag)
                .filter(|v| !v.is_empty())
                .or_else(|| env(l.env).filter(|v| !v.is_empty()))
                .map(PathBuf::from)
        };
        Self {
            docs: pick(&DOCS),
            vocabulary: pick(&VOCABULARY),
            families: pick(&FAMILIES),
            primitives: pick(&PRIMITIVES),
        }
    }

    /// One plain line for each location that is unset or missing on disk.
    #[must_use]
    pub fn notices(&self) -> Vec<String> {
        [
            (&DOCS, &self.docs, true),
            (&VOCABULARY, &self.vocabulary, false),
            (&FAMILIES, &self.families, false),
            (&PRIMITIVES, &self.primitives, false),
        ]
        .into_iter()
        .filter_map(|(l, path, is_dir)| match path {
            None => Some(format!(
                "no {} configured, so {}; set {} or {} to {}",
                l.flag.trim_start_matches('-'),
                l.rules,
                l.flag,
                l.env,
                l.holds
            )),
            Some(p) if (is_dir && !p.is_dir()) || (!is_dir && !p.is_file()) => Some(format!(
                "{} {} does not exist, so {}",
                l.flag,
                p.display(),
                l.rules
            )),
            Some(_) => None,
        })
        .collect()
    }

    /// File stems in the docs directory that are the registry's own pages or
    /// the directory's index, not names: the configured tables, and a doc
    /// named after the directory that holds it.
    fn own_pages(&self) -> BTreeSet<String> {
        [&self.docs, &self.vocabulary, &self.families]
            .into_iter()
            .flatten()
            .filter_map(|p| p.file_stem().or_else(|| p.file_name()))
            .map(|s| fold(&s.to_string_lossy()))
            .collect()
    }
}

/// Linked repos that do not exist under `root` — dead links, gated at zero.
///
/// # Errors
/// Propagates filesystem errors from reading `docs`.
pub fn dead_links(root: &Path, docs: &Path) -> std::io::Result<Vec<(String, String)>> {
    scan_docs(root, docs, linked_repos)
}

/// Cited repos that do not exist under `root`.
///
/// **The oracle is the local checkout, so a repo that exists on GitHub but is
/// not cloned reads as a phantom.** That is a real limit, not a theoretical
/// one, and it is why this gate belongs in a CI job that clones the org rather
/// than on a workstation. Spot-checked 2026-08-08 on three findings
/// (`utsuroi`, `veneziana`, `checkout`): all three return 404 from the GitHub
/// API, against a control repo that resolves — so on today's checkout of
/// 978 repos the two oracles agree.
///
/// # Errors
/// Propagates filesystem errors from reading `docs`.
pub fn phantom_repos(root: &Path, docs: &Path) -> std::io::Result<Vec<(String, String)>> {
    scan_docs(root, docs, cited_repos)
}

/// Walk `docs/*.md`, extract names with `extract`, keep the missing.
///
/// One walk shared by both rules, so a fix to the traversal cannot land for
/// dead links and miss bare citations.
fn scan_docs(
    root: &Path,
    docs: &Path,
    extract: fn(&str) -> Vec<String>,
) -> std::io::Result<Vec<(String, String)>> {
    if !docs.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for entry in std::fs::read_dir(docs)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().is_none_or(|e| e != "md") {
            continue;
        }
        let Ok(src) = std::fs::read_to_string(&path) else {
            continue;
        };
        let doc = entry.file_name().to_string_lossy().into_owned();
        for name in extract(&src) {
            if root.join(&name).is_dir() {
                continue;
            }
            if seen.insert(name.clone()) {
                out.push((name, doc.clone()));
            }
        }
    }
    Ok(out)
}

/// Gather the whole corpus from an org checkout and the configured registry.
///
/// `root` is the org directory (`~/code/github/pleme-io`). Walks only what it
/// needs — repo directory names, then whatever [`Registry`] locations are
/// configured: design-doc filenames and the two registry tables — and
/// **never consults a `.gitignore`**, which is the specific reason the
/// prescribed `rg` sweep returned a silent zero.
///
/// # Errors
/// Propagates filesystem errors. A scan that swallowed an unreadable directory
/// would report a zero it did not earn — the same rule [`crate::scan`] follows.
pub fn scan_corpus(root: &Path, registry: &Registry) -> std::io::Result<Corpus> {
    let mut c = Corpus::default();

    for entry in std::fs::read_dir(root)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        c.see(&name, Surface::Repo, &name);
    }

    if let Some(docs) = registry.docs.as_deref().filter(|d| d.is_dir()) {
        // Docs whose stem is a heading, not a minted name.
        const NOT_NAMES: &[&str] = &["readme", "index", "claude", "license"];
        let own = registry.own_pages();
        for entry in std::fs::read_dir(docs)? {
            let entry = entry?;
            let f = entry.file_name().to_string_lossy().into_owned();
            let Some(stem) = f.strip_suffix(".md") else {
                continue;
            };
            let folded = fold(stem);
            if NOT_NAMES.contains(&folded.as_str()) || own.contains(&folded) {
                continue;
            }
            c.see(stem, Surface::DesignDoc, stem);
        }
    }
    if let Some(src) = read_table(registry.vocabulary.as_deref()) {
        for (w, surface) in names_in_vocabulary(&src) {
            c.see(&w, surface, &w);
        }
    }
    if let Some(src) = read_table(registry.families.as_deref()) {
        for (w, surface) in names_in_naming_families(&src) {
            c.see(&w, surface, &w);
        }
    }

    Ok(c)
}

/// The text of a configured table, or `None` when it is unset or unreadable.
/// [`Registry::notices`] is what reports the missing case.
#[must_use]
pub fn read_table(path: Option<&Path>) -> Option<String> {
    path.and_then(|p| std::fs::read_to_string(p).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_word_never_enters_the_corpus() {
        // The guard, and its anti-vacuity half in the same test: refusing empties
        // is only correct if real words still land. A guard that dropped
        // everything would also make the gate green, and that is the failure this
        // pairing rules out.
        let mut c = Corpus::default();
        c.see("", Surface::RoomToGrow, "``");
        c.see("   ", Surface::Term, "`   `");
        assert!(
            c.sightings.is_empty(),
            "an empty or whitespace-only word must be refused, got {:?}",
            c.sightings.keys().collect::<Vec<_>>()
        );

        c.see("kumihan", Surface::RoomToGrow, "`kumihan`");
        assert_eq!(
            c.sightings.keys().collect::<Vec<_>>(),
            vec!["kumihan"],
            "a real word must still be recorded — otherwise the guard is a mute button"
        );
    }

    #[test]
    fn a_real_stale_reservation_still_reports_after_the_empty_guard() {
        // The guard must not buy a green gate by silencing genuine findings. A
        // word both advertised as untaken AND claimed elsewhere is exactly the
        // `bancada` shape this lint exists for, and it must survive.
        let mut c = Corpus::default();
        c.see("bancada", Surface::RoomToGrow, "`bancada` (workbench)");
        c.see("bancada", Surface::FamilyMember, "`bancada`");
        let stale = stale_reservations(&c);
        assert_eq!(
            stale.len(),
            1,
            "a genuine stale reservation must still fire"
        );
        assert_eq!(stale[0].word, "bancada");
    }

    fn corpus(rows: &[(&str, Surface)]) -> Corpus {
        let mut c = Corpus::default();
        for (w, s) in rows {
            c.see(w, *s, w);
        }
        c
    }

    /// Diacritics must not split one word into two verdicts.
    #[test]
    fn folding_unifies_the_fleets_own_disagreeing_spellings() {
        assert_eq!(fold("alfândega"), fold("ALFANDEGA"));
        assert_eq!(fold("mutirão"), fold("mutirao"));
        assert_eq!(fold("Lançadeira"), "lancadeira");
    }

    /// THE REGRESSION. bancada was in Room-to-grow AND registered; an author
    /// consulting the family table was told it was available.
    #[test]
    fn a_reserved_word_that_is_already_taken_is_reported() {
        let c = corpus(&[
            ("bancada", Surface::RoomToGrow),
            ("bancada", Surface::Registry),
        ]);
        let stale = stale_reservations(&c);
        assert_eq!(stale.len(), 1, "the bancada drift must be caught");
        assert_eq!(stale[0].word, "bancada");
        assert!(stale[0].claimed_by.contains(&Surface::Registry));
    }

    /// A genuinely untaken reservation is not a finding — otherwise every
    /// Room-to-grow column would be permanently red and the gate ignored.
    #[test]
    fn an_untaken_reservation_is_not_a_finding() {
        let c = corpus(&[("andaime", Surface::RoomToGrow)]);
        assert!(stale_reservations(&c).is_empty());
    }

    /// Room-to-grow blocks a MINTER without counting as a thing. Both halves
    /// matter: free=false, but it is not evidence the primitive exists.
    #[test]
    fn room_to_grow_is_reserved_but_is_not_a_thing() {
        let c = corpus(&[("alicerce", Surface::RoomToGrow)]);
        assert!(
            !c.is_free("alicerce"),
            "a reserved word is not free to mint"
        );
        assert!(!Surface::RoomToGrow.is_a_thing());
        assert!(phantoms(&c).is_empty(), "a reservation is not a phantom");
    }

    /// The 48: a doc or repo exists, the registry does not know.
    #[test]
    fn a_doc_without_a_registry_row_is_unregistered() {
        let c = corpus(&[
            ("eclusa", Surface::DesignDoc),
            ("postigo", Surface::DesignDoc),
            ("postigo", Surface::Registry),
        ]);
        assert_eq!(unregistered(&c), vec!["eclusa".to_string()]);
    }

    /// camelot-incept: cited as a repo, is not one.
    #[test]
    fn a_named_thing_that_does_not_exist_is_a_phantom() {
        let c = corpus(&[
            ("camelot-incept", Surface::FamilyMember),
            ("magma", Surface::FamilyMember),
            ("magma", Surface::DesignDoc),
        ]);
        assert_eq!(phantoms(&c), vec!["camelot-incept".to_string()]);
    }

    /// The payoff: the shared engine polices this namespace unchanged.
    #[test]
    fn the_shared_collision_engine_runs_over_names_unchanged() {
        let c = corpus(&[("bancada", Surface::Registry), ("bancada", Surface::Repo)]);
        let found = crate::collisions(&c.declarations());
        assert_eq!(
            found.len(),
            1,
            "two surfaces claiming one word is a collision"
        );
        assert_eq!(found[0].keyword, "bancada");
    }

    /// is_free answers step 4's actual question across every surface.
    #[test]
    fn is_free_consults_the_whole_corpus_not_just_the_registry() {
        let c = corpus(&[("suri", Surface::Repo)]);
        assert!(
            !c.is_free("suri"),
            "a repo with no doc still claims its name"
        );
        assert!(c.is_free("nomes"), "an untouched word is free");
    }

    // ── the scanners ───────────────────────────────────────────────

    #[test]
    fn vocabulary_rows_keep_diacritics_and_drop_glosses() {
        let src = "\
## Naming

| Term | Meaning |
|---|---|
| **alfândega** | the receipt-gated registry boundary |
| **banken** (番犬) | pleme-io-native k9s |
| not bolded | ignored |
| **two words here** | ignored: a name is one token |
";
        assert_eq!(
            names_in_vocabulary(src),
            vec![
                ("alfândega".to_string(), Surface::Registry),
                ("banken".to_string(), Surface::Registry),
            ]
        );
    }

    /// The distinction that made the first live run report 209 registered
    /// names when the real figure was a fraction of that.
    #[test]
    fn only_the_naming_section_registers_a_name() {
        let src = "\
## Structure

| **typescape** | the typed primitive surface |
| **HelmRelease** | a Flux kind |

## Naming

| **terreiro** | Arena / enclosed Lisp VM. |
| **Naming law** | The generative doctrine … |
| **Mnemonic law** | A pleme-io name teaches its job. |
| **Hebrew (akeyless-facing) names** | Applied to methodologies. |
";
        assert_eq!(
            names_in_vocabulary(src),
            vec![
                // A glossary type claims its word without registering a name.
                ("typescape".to_string(), Surface::Term),
                ("terreiro".to_string(), Surface::Registry),
            ],
            "capitalized meta-rows are prose ABOUT naming, not names — and \
             `Hebrew (akeyless-facing) names` reduces to the single token \
             `Hebrew`, so the case must be checked after the paren is stripped"
        );
    }

    /// The diacritic split is the whole reason `fold` exists: the registry row
    /// is `alfândega` and the doc's filename is `ALFANDEGA`, and they must meet.
    #[test]
    fn the_registry_row_and_the_ascii_filename_fold_together() {
        let mut c = Corpus::default();
        for (w, s) in names_in_vocabulary("## Naming\n| **alfândega** | … |") {
            c.see(&w, s, &w);
        }
        c.see("ALFANDEGA", Surface::DesignDoc, "ALFANDEGA");
        assert_eq!(c.sightings.len(), 1, "one name, not two");
        assert!(unregistered(&c).is_empty(), "the row DOES cover the doc");
    }

    /// A glossary type row does NOT discharge a doc's naming registration.
    #[test]
    fn a_term_row_does_not_count_as_registration() {
        let mut c = Corpus::default();
        c.see("bacia", Surface::Term, "bacia");
        c.see("BACIA", Surface::DesignDoc, "BACIA");
        assert_eq!(unregistered(&c), vec!["bacia".to_string()]);
        assert!(!c.is_free("bacia"), "but the word is still taken");
    }

    #[test]
    fn cited_repos_are_extracted_from_prose_and_links() {
        let src = "see [`pleme-io/camelot-incept`](https://github.com/pleme-io/camelot-incept) \
                   and pleme-io/manual/blob/main/BUILD.md";
        assert_eq!(
            cited_repos(src),
            vec!["camelot-incept".to_string(), "manual".to_string()],
            "a deep link cites the repo it is rooted at, not the whole path"
        );
    }

    /// Every exclusion below is a false positive the first live run produced.
    /// A URL inside a fenced example manifest is illustrative, not a citation.
    /// This is the whole difference between the corpus's two apparent dead
    /// links and its one real one.
    #[test]
    fn a_url_inside_a_code_fence_is_not_a_link() {
        let src = "\
Real reference: [`x`](https://github.com/pleme-io/openclaw-artifact-registry)

```yaml
    gitRepository:
      url: https://github.com/pleme-io/terreno-cloudflare
```
";
        assert_eq!(
            linked_repos(src),
            vec!["openclaw-artifact-registry".to_string()],
            "the fenced ArchitectureGem example must not count as a citation"
        );
    }

    /// The two rules are deliberately different strengths.
    #[test]
    fn a_bare_mention_is_a_citation_but_not_a_link() {
        let src = "we will create pleme-io/mesh-platform next quarter";
        assert_eq!(cited_repos(src), vec!["mesh-platform".to_string()]);
        assert!(
            linked_repos(src).is_empty(),
            "a plan naming a future repo is not a dead link"
        );
    }

    #[test]
    fn a_repo_named_like_the_org_does_not_cite_its_path_segments() {
        let src = "[`kotae`](https://github.com/pleme-io/pleme-io/blob/main/docs/kotae.md), \
                   pleme-io/pleme-io/tree/main/docs and pleme-io/pleme-io/raw/main/x.md";
        assert_eq!(
            cited_repos(src),
            vec!["pleme-io".to_string()],
            "the repo is the segment after the org; blob, tree and raw are path segments"
        );
    }

    #[test]
    fn the_four_non_citation_shapes_are_excluded() {
        for src in [
            "wire `ghcr.io/pleme-io/mysql:8` into the chart", // an image, not a repo
            "emit `pleme-io/crossplane-<provider>` per backend", // truncated placeholder
            "see pleme-io/CLAUDE.md",                         // a file
            "`pleme-io/${V}-go` is generated",                // a template
            "commit pleme-io/9854099",                        // a number
        ] {
            assert!(
                cited_repos(src).is_empty(),
                "should not be a citation: {src}"
            );
        }
        // …and the shape that must still be caught: a flake input naming a
        // repo that does not exist.
        assert_eq!(
            cited_repos("inputs.checkout.url = \"github:pleme-io/checkout\";"),
            vec!["checkout".to_string()]
        );
    }

    #[test]
    fn family_columns_split_members_from_room_to_grow() {
        let src = "\
| Family | Domain | Members (shipped) | Room to grow (untaken) |
|---|---|---|---|
| **Craft** 匠 | making | `bancada`, `tatara` | `torno` (lathe), `bigorna` (anvil) |
| **The Loom** 機 | weaving | `urdume` | `fiada` (course/row) |
";
        let got = names_in_naming_families(src);
        assert_eq!(
            got,
            vec![
                ("bancada".into(), Surface::FamilyMember),
                ("tatara".into(), Surface::FamilyMember),
                ("torno".into(), Surface::RoomToGrow),
                ("bigorna".into(), Surface::RoomToGrow),
                ("urdume".into(), Surface::FamilyMember),
                ("fiada".into(), Surface::RoomToGrow),
            ]
        );
    }

    /// The header row must not be read as a family whose "members" are the
    /// words *Members* and *Room to grow*.
    #[test]
    fn the_table_header_is_not_a_family() {
        let src = "| Family | Domain | Members (shipped) | Room to grow |\n|---|---|---|---|\n";
        assert!(names_in_naming_families(src).is_empty());
    }

    /// **The bug that made all 19 of the first live run's findings false.**
    /// The naming doc's law table has *shipped examples* in the same column
    /// position the family table uses for *Room to grow*.
    #[test]
    fn the_law_tables_examples_column_is_not_room_to_grow() {
        let src = "\
| Language | Layer | The word denotes… | Examples |
|---|---|---|---|
| **Japanese (日本語)** | substrate | the essence | `mado`, `tatara`, `shikumi` |

Some prose between the tables.

| Family | Domain | Members (shipped) | Room to grow (untaken) |
|---|---|---|---|
| **Craft** 匠 | making | `tatara` | `torno` (lathe) |
";
        let got = names_in_naming_families(src);
        assert!(
            !got.contains(&("mado".into(), Surface::RoomToGrow)),
            "a shipped example is not an untaken reserve"
        );
        assert_eq!(
            got,
            vec![
                ("tatara".into(), Surface::FamilyMember),
                ("torno".into(), Surface::RoomToGrow),
            ],
            "the law table contributes nothing; only the family table does"
        );
    }

    /// Position-independence is the point of binding by header.
    #[test]
    fn reordered_columns_do_not_invert_the_verdict() {
        let src = "\
| Family | Room to grow (untaken) | Members (shipped) |
|---|---|---|
| **Craft** 匠 | `torno` (lathe) | `tatara` |
";
        assert_eq!(
            names_in_naming_families(src),
            vec![
                ("tatara".into(), Surface::FamilyMember),
                ("torno".into(), Surface::RoomToGrow),
            ]
        );
    }

    /// A rejected word stays collected. Rejected is not free — re-proposing it
    /// is precisely what the annotation exists to stop.
    #[test]
    fn a_rejected_word_is_still_claimed() {
        let src = "| Family | Domain | Members (shipped) | Room to grow (untaken) |\n\
                   | **Craft** 匠 | making | `bancada` | \
                   *rejected, do not re-propose:* `oficina` (workshop) |\n";
        let got = names_in_naming_families(src);
        assert!(got.contains(&("oficina".into(), Surface::RoomToGrow)));
        let mut c = Corpus::default();
        for (w, s) in got {
            c.see(&w, s, &w);
        }
        assert!(!c.is_free("oficina"));
    }

    /// Cells backtick paths and prose too; those are not candidate names.
    #[test]
    fn backticked_paths_and_phrases_are_not_names() {
        assert_eq!(
            backticked("`caixa` (box) see `manual/CAIXA.md` and `two words`"),
            vec![("caixa".to_string(), true)]
        );
    }

    /// The gloss is what separates a reservation from a prose mention.
    #[test]
    fn only_a_glossed_word_reserves_room_to_grow() {
        let src = "\
| Family | Domain | Members (shipped) | Room to grow (untaken) |
|---|---|---|---|
| **Craft** 匠 | making | `tatara` | `kanna` (plane) — \
*`oficina` (workshop) is rejected: it is the room that contains a `bancada`* |
";
        let got = names_in_naming_families(src);
        assert!(got.contains(&("kanna".into(), Surface::RoomToGrow)));
        assert!(
            got.contains(&("oficina".into(), Surface::RoomToGrow)),
            "a rejected word is still not free"
        );
        assert!(
            !got.contains(&("bancada".into(), Surface::RoomToGrow)),
            "a word the cell merely mentions in prose reserves nothing"
        );
    }

    /// The bug this whole tool replaces, reproduced as a unit: a word in the
    /// untaken column that the registry already spent.
    #[test]
    fn the_bancada_incident_is_caught_end_to_end() {
        let vocab = "## Naming\n| **bancada** | banken's session surface |";
        let naming = "| Family | Domain | Members (shipped) | Room to grow (untaken) |\n\
                      | **Craft** 匠 | making | `tatara` | `bancada` (workbench), `torno` (lathe) |";
        let mut c = Corpus::default();
        for (w, s) in names_in_vocabulary(vocab) {
            c.see(&w, s, &w);
        }
        for (w, s) in names_in_naming_families(naming) {
            c.see(&w, s, &w);
        }
        let stale = stale_reservations(&c);
        assert_eq!(stale.len(), 1);
        assert_eq!(stale[0].word, "bancada");
        assert_eq!(stale[0].claimed_by, vec![Surface::Registry]);
        assert!(!c.is_free("bancada"), "and step 4 now answers correctly");
    }

    /// A throwaway org checkout plus a registry that lives beside it:
    ///
    /// ```text
    /// org/alpha/  org/beta/  org/.hidden/  org/stray.txt
    /// docs/GAMMA.md   cites pleme-io/alpha (exists) and pleme-io/zeta (missing)
    /// docs/EPSILON.md links github.com/pleme-io/zeta, cites pleme-io/omega
    /// docs/notes.txt  cites pleme-io/ignored (not a .md doc)
    /// docs/DOCS.md    the directory's own index
    /// docs/README.md  a heading, not a name
    /// tables/VOCAB.md   one `## Naming` row, `delta`
    /// tables/FAMILY.md  member `beta`, room to grow `kappa`
    /// ```
    struct Fixture {
        base: PathBuf,
    }

    impl Fixture {
        fn new(tag: &str) -> Self {
            let base =
                std::env::temp_dir().join(format!("tatara-keywords-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&base);
            for d in ["org/alpha", "org/beta", "org/.hidden", "docs", "tables"] {
                std::fs::create_dir_all(base.join(d)).unwrap();
            }
            let w = |p: &str, s: &str| std::fs::write(base.join(p), s).unwrap();
            w("org/stray.txt", "not a repo");
            w("docs/GAMMA.md", "see pleme-io/alpha and pleme-io/zeta\n");
            w(
                "docs/EPSILON.md",
                "<https://github.com/pleme-io/zeta> and pleme-io/omega\n",
            );
            w("docs/notes.txt", "see pleme-io/ignored\n");
            w("docs/DOCS.md", "index\n");
            w("docs/README.md", "readme\n");
            w("tables/VOCAB.md", "## Naming\n| **delta** | the gloss |\n");
            w(
                "tables/FAMILY.md",
                "| Family | Domain | Members (shipped) | Room to grow (untaken) |\n\
                 |---|---|---|---|\n\
                 | **Craft** 匠 | making | `beta` | `kappa` (a reserve) |\n",
            );
            w(
                "tables/PRIMS.tlisp",
                "(defprimitives :measured-on \"2026-12-10\")\n",
            );
            Self { base }
        }

        fn org(&self) -> PathBuf {
            self.base.join("org")
        }

        fn registry(&self) -> Registry {
            Registry {
                docs: Some(self.base.join("docs")),
                vocabulary: Some(self.base.join("tables/VOCAB.md")),
                families: Some(self.base.join("tables/FAMILY.md")),
                primitives: Some(self.base.join("tables/PRIMS.tlisp")),
            }
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.base);
        }
    }

    fn surfaces_of(c: &Corpus) -> BTreeMap<String, BTreeSet<Surface>> {
        c.sightings
            .iter()
            .map(|(w, s)| (w.clone(), s.iter().map(|(sf, _)| *sf).collect()))
            .collect()
    }

    /// Unset is OFF, and OFF says so: one line per location, each naming the
    /// flag and the variable that would turn it on. The repo scan still runs,
    /// and nothing from the registry leaks in.
    #[test]
    fn an_unset_registry_turns_its_rules_off_and_says_how_to_set_it() {
        let notices = Registry::default().notices();
        assert_eq!(notices.len(), 4, "{notices:?}");
        for (line, flag, env) in [
            (&notices[0], "--docs", "TATARA_KEYWORDS_DOCS"),
            (&notices[1], "--vocabulary", "TATARA_KEYWORDS_VOCABULARY"),
            (&notices[2], "--families", "TATARA_KEYWORDS_FAMILIES"),
            (&notices[3], "--primitives", "TATARA_KEYWORDS_PRIMITIVES"),
        ] {
            assert!(line.starts_with("no "), "{line}");
            assert!(line.contains(flag) && line.contains(env), "{line}");
            assert!(line.contains(" are off"), "{line}");
        }

        let f = Fixture::new("unset");
        let c = scan_corpus(&f.org(), &Registry::default()).unwrap();
        let mut want = BTreeMap::new();
        want.insert("alpha".to_string(), BTreeSet::from([Surface::Repo]));
        want.insert("beta".to_string(), BTreeSet::from([Surface::Repo]));
        assert_eq!(surfaces_of(&c), want);
    }

    /// Set is ON: the same fixture with every location configured reads the
    /// design-doc names, the registry row and both family columns, and skips
    /// the registry's own pages, headings, hidden directories and plain files.
    #[test]
    fn a_configured_registry_reads_the_fixture_tables() {
        let f = Fixture::new("set");
        let r = f.registry();
        assert!(r.notices().is_empty(), "{:?}", r.notices());
        let c = scan_corpus(&f.org(), &r).unwrap();
        let mut want = BTreeMap::new();
        want.insert("alpha".to_string(), BTreeSet::from([Surface::Repo]));
        want.insert(
            "beta".to_string(),
            BTreeSet::from([Surface::Repo, Surface::FamilyMember]),
        );
        want.insert("gamma".to_string(), BTreeSet::from([Surface::DesignDoc]));
        want.insert("epsilon".to_string(), BTreeSet::from([Surface::DesignDoc]));
        want.insert("delta".to_string(), BTreeSet::from([Surface::Registry]));
        want.insert("kappa".to_string(), BTreeSet::from([Surface::RoomToGrow]));
        assert_eq!(surfaces_of(&c), want);
    }

    /// The two repo-citation rules read only the configured docs directory,
    /// skip non-Markdown files and repos that exist, and report each missing
    /// repo once, against the first doc that cited it.
    #[test]
    fn the_citation_rules_read_the_configured_docs_directory() {
        let f = Fixture::new("cite");
        let docs = f.base.join("docs");
        let mut phantom = phantom_repos(&f.org(), &docs).unwrap();
        phantom.sort();
        let names: Vec<&str> = phantom.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, vec!["omega", "zeta"], "{phantom:?}");
        assert_eq!(
            dead_links(&f.org(), &docs).unwrap(),
            vec![("zeta".to_string(), "EPSILON.md".to_string())]
        );
        let gone = f.base.join("no-such-dir");
        assert!(phantom_repos(&f.org(), &gone).unwrap().is_empty());
        assert!(dead_links(&f.org(), &gone).unwrap().is_empty());
    }

    /// A configured path that is missing, or the wrong kind, is reported and
    /// read as nothing; a good path is silent.
    #[test]
    fn a_missing_or_wrong_kind_location_is_reported_and_read_as_nothing() {
        let f = Fixture::new("missing");
        let r = Registry {
            docs: Some(f.base.join("tables/VOCAB.md")),
            vocabulary: Some(f.base.join("tables")),
            families: Some(f.base.join("tables/NOPE.md")),
            primitives: Some(f.base.join("tables/NOPE.tlisp")),
        };
        let n = r.notices();
        assert_eq!(n.len(), 4, "{n:?}");
        assert!(n[0].starts_with("--docs ") && n[0].contains("does not exist"));
        assert!(n[1].starts_with("--vocabulary ") && n[1].contains("does not exist"));
        assert!(n[2].starts_with("--families ") && n[2].contains("does not exist"));
        let c = scan_corpus(&f.org(), &r).unwrap();
        assert_eq!(c.sightings.len(), 2, "repos only: {c:?}");
        assert_eq!(read_table(None), None);
        assert_eq!(read_table(Some(&f.base.join("tables/NOPE.md"))), None);
        assert_eq!(
            read_table(Some(&f.base.join("docs/DOCS.md"))).as_deref(),
            Some("index\n")
        );
    }

    // ── edge-mirror and orphans ─────────────────────────────────────

    #[test]
    fn references_lists_are_parsed_up_to_the_prose() {
        let src = "| **holofote** | … `references:` kotae, handan, shikumi. Tier-honest: … |\n\
                   | **saiban** | … `references:` handan, ran — explanation continues |\n\
                   | **noedges** | a row with no references marker |\n\
                   | **empty** | … `references:` — none yet |";
        let m = references_by_row(src);
        assert_eq!(
            m.get("holofote").map(|v| v.as_slice()),
            Some(
                &[
                    "kotae".to_string(),
                    "handan".to_string(),
                    "shikumi".to_string()
                ][..]
            )
        );
        assert_eq!(
            m.get("saiban").map(|v| v.as_slice()),
            Some(&["handan".to_string(), "ran".to_string()][..])
        );
        assert!(!m.contains_key("noedges"));
        assert!(!m.contains_key("empty"), "an empty list reserves nothing");
    }

    /// RED RUN for the forward leg: a references edge with no needs edge is a
    /// violation, and the remediation names both fixes.
    #[test]
    fn a_reference_without_a_needs_is_reported() {
        let base = std::env::temp_dir().join(format!("edge-mirror-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("bidama-alpha")).unwrap();
        std::fs::create_dir_all(base.join("bidama-beta")).unwrap();
        // alpha references beta but declares nothing.
        let vocab = "## Naming\n| **alpha** | x `references:` beta |";
        let mut c = Corpus::default();
        for (w, s) in names_in_vocabulary(vocab) {
            c.see(&w, s, &w);
        }
        let found = edge_mirror(&base, &c, vocab).unwrap();
        assert_eq!(found.len(), 1, "the un-mirrored edge must fire");
        assert_eq!(found[0].word, "alpha");
        assert!(found[0].detail.contains("beta"));
        let _ = std::fs::remove_dir_all(&base);
    }

    /// RED RUN for the reverse leg: a needs entry naming a REGISTERED word
    /// with no references edge fires; one naming an unregistered library
    /// bidama does not.
    #[test]
    fn a_needs_of_a_registered_name_without_a_reference_is_reported() {
        let base = std::env::temp_dir().join(format!("edge-mirror-rev-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("bidama-alpha")).unwrap();
        std::fs::create_dir_all(base.join("bidama-delta")).unwrap();
        std::fs::create_dir_all(base.join("bidama-retsu")).unwrap();
        std::fs::write(
            base.join("bidama-alpha/Bluefile"),
            "package(\"bidama-alpha\", \"0.1.0\")\nneeds(\"delta\")\nneeds(\"retsu\")\n",
        )
        .unwrap();
        let vocab = "## Naming\n| **alpha** | x `references:` — none |\n\
                     | **delta** | a registered name |\n";
        let mut c = Corpus::default();
        for (w, s) in names_in_vocabulary(vocab) {
            c.see(&w, s, &w);
        }
        let found = edge_mirror(&base, &c, vocab).unwrap();
        assert_eq!(
            found.len(),
            1,
            "delta (registered, needed, unreferenced) fires; retsu (unregistered \
             library) must not — got {found:?}"
        );
        assert_eq!(found[0].word, "alpha");
        let _ = std::fs::remove_dir_all(&base);
    }

    /// GREEN half: mirrored edges and non-package rows report nothing.
    #[test]
    fn mirrored_edges_and_non_bidama_rows_report_nothing() {
        let base = std::env::temp_dir().join(format!("edge-mirror-green-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("bidama-alpha")).unwrap();
        std::fs::create_dir_all(base.join("bidama-beta")).unwrap();
        // A nested level Bluefile counts too.
        std::fs::create_dir_all(base.join("bidama-alpha/bidamas/alpha/store")).unwrap();
        std::fs::write(
            base.join("bidama-alpha/Bluefile"),
            "package(\"bidama-alpha\", \"0.1.0\")\nneeds(\"beta\")\n",
        )
        .unwrap();
        let vocab = "## Naming\n| **alpha** | x `references:` beta |\n\
                     | **concept** | not a package |";
        let mut c = Corpus::default();
        for (w, s) in names_in_vocabulary(vocab) {
            c.see(&w, s, &w);
        }
        assert!(edge_mirror(&base, &c, vocab).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&base);
    }

    /// RED RUN for orphans: a registry row no family holds is one; a family
    /// member is not.
    #[test]
    fn a_registered_name_no_family_holds_is_an_orphan() {
        let c = corpus(&[
            ("orfa", Surface::Registry),
            ("handan", Surface::Registry),
            ("handan", Surface::FamilyMember),
        ]);
        assert_eq!(orphan_words(&c), vec!["orfa".to_string()]);
    }

    /// The flag wins over the environment; an empty value is unset.
    #[test]
    fn the_flag_wins_and_an_empty_value_is_unset() {
        let flags = |f: &str| match f {
            "--docs" => Some("/flag/docs".to_string()),
            "--vocabulary" => Some(String::new()),
            _ => None,
        };
        let env = |v: &str| match v {
            "TATARA_KEYWORDS_DOCS" => Some("/env/docs".to_string()),
            "TATARA_KEYWORDS_VOCABULARY" => Some("/env/vocab".to_string()),
            "TATARA_KEYWORDS_FAMILIES" => Some(String::new()),
            _ => None,
        };
        let r = Registry::resolve(flags, env);
        assert_eq!(r.docs, Some(PathBuf::from("/flag/docs")));
        assert_eq!(r.vocabulary, Some(PathBuf::from("/env/vocab")));
        assert_eq!(r.families, None);
        assert_eq!(Registry::resolve(|_| None, |_| None), Registry::default());
        assert_eq!(
            Registry::FLAGS,
            ["--docs", "--vocabulary", "--families", "--primitives"]
        );
    }
}
