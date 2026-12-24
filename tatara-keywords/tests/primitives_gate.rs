//! The factory-primitive gate, each rule shown both refusing and passing.

use std::path::PathBuf;

use tatara_keywords::primitives::{table_names, tokens, Finding, Primitives};

fn root(tag: &str) -> PathBuf {
    let base = std::env::temp_dir().join(format!(
        "tatara-keywords-primitives-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("docs")).unwrap();
    std::fs::create_dir_all(base.join("code")).unwrap();
    std::fs::write(
        base.join("docs/STANDARD.md"),
        "Rules GS-1 and GS-2 hold; see also GS-1..GS-2 and AGS-9.\n",
    )
    .unwrap();
    std::fs::write(
        base.join("code/loop.b"),
        "subscribe(\"factory.>\")\npublish(\"factory.regen.decided.\" + row)\n\
         publish(\"factory.regen.decided.alpha\")\nload(\"factory.nix\")\n",
    )
    .unwrap();
    std::fs::write(
        base.join("docs/ONTOLOGY.md"),
        "## 3. Registry\n\n| Name | Gloss |\n|---|---|\n| `GS-1` | one IR |\n\
         | `GS-2` | byte-identical |\n| `factory.regen.decided` | regen decision |\n\n## 4. Waste\n\
         | `not-a-row` | outside the section |\n",
    )
    .unwrap();
    base
}

const CLEAN: &str = r#"
(defprimitives
  :measured-on "2026-12-10"
  :primitives (
    (:name "GS-1" :meaning "one-ir" :gloss "one IR per domain" :department "gate" :status "designed")
    (:name "GS-2" :meaning "byte-identity" :gloss "equal IR gives equal bytes" :department "gate" :status "designed")
    (:name "factory.regen.decided" :meaning "regen-decision" :gloss "the dispatch decision per row"
     :department "event" :status "shipped" :aliases ("regen decided")))
  :watches (
    (:path "docs/STANDARD.md" :prefix "GS-" :tail "digits")
    (:path "code/loop.b" :prefix "factory." :tail "subject" :ignore ("factory.nix")))
  :tables ((:path "docs/ONTOLOGY.md" :heading "Registry")))
"#;

fn parse(src: &str) -> Primitives {
    Primitives::from_lisp(src).expect("the registry must parse")
}

#[test]
fn a_clean_registry_reads_every_watched_file_and_finds_nothing() {
    let r = parse(CLEAN).check(&root("clean")).unwrap();
    assert_eq!(r.read.len(), 3, "{r:?}");
    assert!(r.unevaluated.is_empty(), "{r:?}");
    assert!(r.findings.is_empty(), "{:?}", r.findings);
}

#[test]
fn the_nested_rows_parse_with_every_field() {
    let p = parse(CLEAN);
    assert_eq!(p.measured_on, "2026-12-10");
    assert_eq!(p.primitives.len(), 3);
    assert_eq!(p.primitives[2].aliases, vec!["regen decided".to_string()]);
    assert_eq!(p.watches[1].ignore, vec!["factory.nix".to_string()]);
    assert_eq!(p.tables[0].heading, "Registry");
}

#[test]
fn one_name_claimed_by_two_entries_is_refused() {
    let src = CLEAN.replace(":aliases (\"regen decided\")", ":aliases (\"GS-1\")");
    let f = parse(&src).check_registry();
    assert!(
        f.iter()
            .any(|x| matches!(x, Finding::NameTwice { name, .. } if name == "gs-1")),
        "{f:?}"
    );
}

#[test]
fn one_meaning_claimed_by_two_entries_is_refused() {
    let src = CLEAN.replace(":meaning \"byte-identity\"", ":meaning \"one-ir\"");
    let f = parse(&src).check_registry();
    assert!(
        f.iter()
            .any(|x| matches!(x, Finding::MeaningTwice { meaning, .. } if meaning == "one-ir")),
        "{f:?}"
    );
}

#[test]
fn a_department_or_status_outside_the_closed_set_is_refused() {
    let src = CLEAN
        .replace(":department \"event\"", ":department \"bus\"")
        .replace(
            ":status \"designed\")\n    (:name \"GS-2\"",
            ":status \"planned\")\n    (:name \"GS-2\"",
        );
    let f = parse(&src).check_registry();
    assert!(
        f.iter().any(|x| matches!(
            x,
            Finding::BadField {
                field: "department",
                ..
            }
        )),
        "{f:?}"
    );
    assert!(
        f.iter().any(|x| matches!(
            x,
            Finding::BadField {
                field: "status",
                ..
            }
        )),
        "{f:?}"
    );
}

#[test]
fn the_legacy_layer_key_still_parses_as_the_department() {
    let src = CLEAN.replace(":department \"event\"", ":layer \"event\"");
    let p = parse(&src);
    assert_eq!(p.primitives[2].department, "event");
    assert!(p.check_registry().is_empty(), "{:?}", p.check_registry());
    let bad = CLEAN.replace(":department \"event\"", ":layer \"bus\"");
    let f = parse(&bad).check_registry();
    assert!(
        f.iter().any(|x| matches!(
            x,
            Finding::BadField {
                field: "department",
                ..
            }
        )),
        "{f:?}"
    );
}

#[test]
fn a_watched_token_with_no_entry_is_refused() {
    let base = root("unregistered");
    std::fs::write(
        base.join("code/loop.b"),
        "publish(\"factory.regen.decided.alpha\")\npublish(\"factory.smoke.alpha\")\n",
    )
    .unwrap();
    std::fs::write(base.join("docs/STANDARD.md"), "GS-1, GS-2 and GS-14.\n").unwrap();
    let r = parse(CLEAN).check(&base).unwrap();
    let missing: Vec<&str> = r
        .findings
        .iter()
        .filter_map(|x| match x {
            Finding::Unregistered { token, .. } => Some(token.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(missing, vec!["GS-14", "factory.smoke.alpha"], "{r:?}");
}

#[test]
fn a_registry_table_must_list_exactly_the_registered_names() {
    let base = root("table");
    std::fs::write(
        base.join("docs/ONTOLOGY.md"),
        "## Registry\n| `GS-1` | x |\n| `stray` | y |\n",
    )
    .unwrap();
    let r = parse(CLEAN).check(&base).unwrap();
    assert!(
        r.findings
            .iter()
            .any(|x| matches!(x, Finding::TableExtra { name, .. } if name == "stray")),
        "{r:?}"
    );
    let gone: Vec<&str> = r
        .findings
        .iter()
        .filter_map(|x| match x {
            Finding::TableMissing { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(gone, vec!["GS-2", "factory.regen.decided"], "{r:?}");
}

#[test]
fn an_absent_watched_file_is_unevaluated_not_clean() {
    let base = root("absent");
    std::fs::remove_file(base.join("code/loop.b")).unwrap();
    let r = parse(CLEAN).check(&base).unwrap();
    assert_eq!(r.unevaluated, vec!["code/loop.b".to_string()]);
    assert_eq!(r.read.len(), 2);
}

#[test]
fn tokens_respect_the_boundary_the_tail_and_wildcards() {
    assert_eq!(
        tokens("GS-1..GS-13 AGS-9 xGS-2", "GS-", "digits"),
        vec!["GS-1".to_string(), "GS-13".to_string()]
    );
    assert_eq!(
        tokens(
            "\"factory.>\" \"factory.gate.\" lib/factory.nix",
            "factory.",
            "subject"
        ),
        vec!["factory.gate".to_string()]
    );
}

#[test]
fn table_names_read_only_the_named_section() {
    let t = "## 3. Registry\n| Name |\n|---|\n| `a` |\n## 4. Waste\n| `b` |\n";
    assert_eq!(table_names(t, "Registry"), vec!["a".to_string()]);
}
