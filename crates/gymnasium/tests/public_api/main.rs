//! Public-API snapshot of the `gymnasium` facade.
//!
//! The facade's root paths are an explicit contract: `src/lib.rs` names every re-export, and
//! `snapshot.rs` pins the sorted root paths grouped by the `cfg` gate that exposes them. Three
//! checks keep the two equal:
//!
//! - `snapshot.rs` imports every pinned path, so a removed or re-gated export fails to compile
//!   under the features that should expose it;
//! - `src/lib.rs` must not glob re-export, so `gymnasium_core` additions cannot leak in;
//! - the explicit re-exports of `src/lib.rs` must equal the snapshot gate by gate, whatever
//!   features this test is built with, so an unpinned addition or a stale pin fails.
//!
//! Run with `cargo test -p gymnasium --test public_api`, and with `--all-features` so every gated
//! group also compiles.

mod snapshot;

use std::collections::BTreeSet;
use std::fmt;
use std::iter::Peekable;
use std::str::Chars;

const LIB_RS: &str = include_str!("../../src/lib.rs");
const SNAPSHOT_RS: &str = include_str!("snapshot.rs");

const UPDATE_HINT: &str = "\
The `gymnasium` facade's root paths are an explicit public contract. If this change is intended, update crates/gymnasium/tests/public_api/\
snapshot.rs in the same change: add or delete one `use gymnasium::Name;` line per path, at the top \
level for an ungated path or inside the `#[cfg(...)] mod` whose predicate matches the gate in \
src/lib.rs (add such a module for a new gate), run `cargo fmt`, and review the diff as a public API \
change. Removing or re-gating a path breaks downstream consumers (Oniro, gymnasium_py): check them \
first. Never restore a glob re-export.";

#[test]
fn facade_has_no_glob_reexport() {
    let globs = parse_facade(LIB_RS).globs;
    assert!(
        globs.is_empty(),
        "src/lib.rs glob re-exports {globs:?}: every public root path must be listed explicitly so \
         that additions to the re-exported crate do not leak into the facade.\n\n{UPDATE_HINT}"
    );
}

#[test]
fn facade_root_paths_match_snapshot() {
    let exported = parse_facade(LIB_RS).paths;
    let pinned = parse_snapshot(SNAPSHOT_RS);
    assert!(
        exported
            .iter()
            .any(|path| path.gate.is_none() && path.name == "Env"),
        "the src/lib.rs re-export parser found no ungated `Env`; fix the parser in \
         tests/public_api/main.rs"
    );

    let unpinned: Vec<_> = exported
        .difference(&pinned)
        .map(ToString::to_string)
        .collect();
    let stale: Vec<_> = pinned
        .difference(&exported)
        .map(ToString::to_string)
        .collect();
    assert!(
        unpinned.is_empty() && stale.is_empty(),
        "the gymnasium facade's public root paths differ from tests/public_api/snapshot.rs.\n\n\
         Exported by src/lib.rs but not pinned in the snapshot:\n{}\n\
         Pinned in the snapshot but not exported by src/lib.rs:\n{}\n\n{UPDATE_HINT}",
        bullet_list(&unpinned),
        bullet_list(&stale),
    );
}

#[test]
#[should_panic(expected = "`cfg_attr` can gate an export")]
fn facade_parser_rejects_cfg_attr() {
    parse_facade(
        r#"
#[cfg_attr(feature = "a", cfg(feature = "b"))]
pub use a::B;
"#,
    );
}

#[test]
fn parsers_read_gates_aliases_and_globs() {
    let facade = parse_facade(
        r#"
//! A comment holding `pub use x::*;` exports nothing.
#![doc(html_root_url = "https://example.org/")]
pub use a::*;
#[cfg(any(feature = "x",
          feature = "y"))]
#[doc(no_inline)]
pub use a::{b::{self, C}, d as E, f as _};
"#,
    );
    assert_eq!(facade.globs, ["a::*"]);
    let gate = Some(r#"any(feature = "x", feature = "y")"#.to_owned());
    let exported: Vec<_> = facade
        .paths
        .iter()
        .map(|path| (path.gate.clone(), path.name.as_str()))
        .collect();
    assert_eq!(
        exported,
        [(gate.clone(), "C"), (gate.clone(), "E"), (gate, "b")]
    );

    let pinned = parse_snapshot(
        r#"
#![expect(unused_imports)]
use gymnasium::A;
#[cfg(feature = "x")]
mod feature_x {
    use gymnasium::B;
}
"#,
    );
    let pinned: Vec<_> = pinned.iter().map(ToString::to_string).collect();
    assert_eq!(
        pinned,
        ["gymnasium::A", r#"#[cfg(feature = "x")] gymnasium::B"#]
    );
}

fn bullet_list(lines: &[String]) -> String {
    use std::fmt::Write as _;

    if lines.is_empty() {
        return "  (none)\n".to_owned();
    }

    let mut list = String::new();
    for line in lines {
        writeln!(&mut list, "  {line}").expect("writing to a String cannot fail");
    }
    list
}

/// One public root path of the facade and the `cfg` predicate gating it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct RootPath {
    /// Canonically spaced predicate, `None` when the path is always exported.
    gate: Option<String>,
    name: String,
}

impl fmt::Display for RootPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.gate {
            Some(gate) => write!(f, "#[cfg({gate})] gymnasium::{}", self.name),
            None => write!(f, "gymnasium::{}", self.name),
        }
    }
}

#[derive(Debug, Default)]
struct Facade {
    paths: BTreeSet<RootPath>,
    globs: Vec<String>,
}

/// Collects the public root paths of `src/lib.rs`, which may hold only attributes and
/// `pub use` declarations.
fn parse_facade(source: &str) -> Facade {
    let mut parser = Parser::new("src/lib.rs", source);
    let mut facade = Facade::default();
    while !parser.at_end() {
        let gate = parser.outer_attributes();
        if !(parser.eat_ident("pub") && parser.eat_ident("use")) {
            parser.fail(
                "src/lib.rs may hold only attributes and `pub use` re-exports; teach \
                 tests/public_api/main.rs any other public item kind before adding it",
            );
        }
        for leaf in parser.use_tree() {
            match leaf {
                Leaf::Glob(prefix) => facade.globs.push(format!("{prefix}::*")),
                Leaf::Path { name, .. } if name == "_" => {}
                Leaf::Path { name, .. } => {
                    facade.paths.insert(RootPath {
                        gate: gate.clone(),
                        name,
                    });
                }
            }
        }
        parser.expect_punct(';');
    }
    facade
}

/// Collects the pinned root paths of `snapshot.rs`: `use gymnasium::Name;` declarations at the
/// top level for ungated paths, and inside one `#[cfg(...)] mod` per gate.
fn parse_snapshot(source: &str) -> BTreeSet<RootPath> {
    let mut parser = Parser::new("tests/public_api/snapshot.rs", source);
    let mut pinned = BTreeSet::new();
    // The gate of the enclosing `#[cfg(...)] mod`, while inside one.
    let mut module_gate: Option<String> = None;
    loop {
        if module_gate.is_some() && parser.eat_punct('}') {
            module_gate = None;
            continue;
        }
        if parser.at_end() {
            if module_gate.is_some() {
                parser.fail("unclosed gate module");
            }
            return pinned;
        }
        let item_gate = parser.outer_attributes();
        if parser.eat_ident("mod") {
            if module_gate.is_some() || item_gate.is_none() {
                parser.fail("gate modules must be top-level and carry exactly one `#[cfg(...)]`");
            }
            parser.ident();
            parser.expect_punct('{');
            module_gate = item_gate;
            continue;
        }
        if !parser.eat_ident("use") {
            parser.fail("expected `use gymnasium::Name;` or a `#[cfg(...)] mod` of them");
        }
        if item_gate.is_some() && module_gate.is_some() {
            parser.fail("a pinned path inside a gate module takes no `cfg` of its own");
        }
        let gate = item_gate.or_else(|| module_gate.clone());
        for leaf in parser.use_tree() {
            match leaf {
                Leaf::Path { path, name } if path == ["gymnasium", name.as_str()] => {
                    if !pinned.insert(RootPath {
                        gate: gate.clone(),
                        name,
                    }) {
                        parser.fail("duplicate pinned path");
                    }
                }
                _ => parser.fail("snapshot entries must be plain `gymnasium::Name` root paths"),
            }
        }
        parser.expect_punct(';');
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Ident(String),
    Literal(String),
    PathSep,
    Punct(char),
}

impl fmt::Display for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ident(text) | Self::Literal(text) => f.write_str(text),
            Self::PathSep => f.write_str("::"),
            Self::Punct(punct) => write!(f, "{punct}"),
        }
    }
}

/// A leaf of a `use` tree: a named import (`path` ends with the imported segment) or a glob.
#[derive(Debug)]
enum Leaf {
    Path { path: Vec<String>, name: String },
    Glob(String),
}

/// A minimal parser for the declaration subset the facade and its snapshot use.
#[derive(Debug)]
struct Parser {
    file: &'static str,
    tokens: Vec<Token>,
    position: usize,
}

impl Parser {
    fn new(file: &'static str, source: &str) -> Self {
        Self {
            file,
            tokens: tokenize(file, source),
            position: 0,
        }
    }

    fn fail(&self, message: &str) -> ! {
        let context: Vec<String> = self.tokens[self.position.min(self.tokens.len())..]
            .iter()
            .take(12)
            .map(ToString::to_string)
            .collect();
        panic!(
            "{}: {message} (at token {} of {}: `{}`)",
            self.file,
            self.position,
            self.tokens.len(),
            context.join(" ")
        );
    }

    fn at_end(&self) -> bool {
        self.position >= self.tokens.len()
    }

    fn bump(&mut self) -> Token {
        let Some(token) = self.tokens.get(self.position).cloned() else {
            self.fail("unexpected end of file");
        };
        self.position += 1;
        token
    }

    fn eat(&mut self, expected: &Token) -> bool {
        let found = self.tokens.get(self.position) == Some(expected);
        if found {
            self.position += 1;
        }
        found
    }

    fn eat_ident(&mut self, ident: &str) -> bool {
        self.eat(&Token::Ident(ident.to_owned()))
    }

    fn eat_punct(&mut self, punct: char) -> bool {
        self.eat(&Token::Punct(punct))
    }

    fn expect_punct(&mut self, punct: char) {
        if !self.eat_punct(punct) {
            self.fail(&format!("expected `{punct}`"));
        }
    }

    fn ident(&mut self) -> String {
        if let Some(Token::Ident(ident)) = self.tokens.get(self.position).cloned() {
            self.position += 1;
            return ident;
        }
        self.fail("expected an identifier");
    }

    /// Consumes inner and outer attributes and returns the canonical predicate of the outer
    /// `#[cfg(...)]`, if any. An outer `#[cfg_attr(...)]` could expand to a gate, so it is
    /// rejected; other attributes do not change which paths are exported.
    fn outer_attributes(&mut self) -> Option<String> {
        let mut gate = None;
        while self.eat_punct('#') {
            let inner = self.eat_punct('!');
            self.expect_punct('[');
            let start = self.position;
            let mut depth = 1_usize;
            while depth > 0 {
                match self.bump() {
                    Token::Punct('[') => depth += 1,
                    Token::Punct(']') => depth -= 1,
                    _ => {}
                }
            }
            let body = &self.tokens[start..self.position - 1];
            if !inner && matches!(body.first(), Some(Token::Ident(name)) if name == "cfg_attr") {
                self.fail("`cfg_attr` can gate an export; use a plain `cfg`");
            }
            if let [
                Token::Ident(name),
                Token::Punct('('),
                predicate @ ..,
                Token::Punct(')'),
            ] = body
                && name == "cfg"
            {
                if inner {
                    self.fail("inner `cfg` attributes are not supported");
                }
                if gate.replace(canonical(predicate)).is_some() {
                    self.fail("combine multiple `cfg` attributes into one `cfg(all(...))`");
                }
            }
        }
        gate
    }

    /// Parses one `use` tree after `use`, returning its leaves with full paths.
    fn use_tree(&mut self) -> Vec<Leaf> {
        let mut leaves = Vec::new();
        self.use_subtree(&mut Vec::new(), &mut leaves);
        leaves
    }

    fn use_subtree(&mut self, prefix: &mut Vec<String>, leaves: &mut Vec<Leaf>) {
        match self.bump() {
            Token::Punct('{') => {
                while !self.eat_punct('}') {
                    self.use_subtree(prefix, leaves);
                    if !self.eat_punct(',') {
                        self.expect_punct('}');
                        break;
                    }
                }
            }
            Token::Punct('*') => leaves.push(Leaf::Glob(prefix.join("::"))),
            Token::PathSep if prefix.is_empty() => self.use_subtree(prefix, leaves),
            Token::Ident(segment) => {
                if self.eat(&Token::PathSep) {
                    prefix.push(segment);
                    self.use_subtree(prefix, leaves);
                    prefix.pop();
                    return;
                }
                let mut path = prefix.clone();
                let name = if self.eat_ident("as") {
                    self.ident()
                } else if segment == "self" {
                    let Some(module) = prefix.last() else {
                        self.fail("`self` import without a module");
                    };
                    module.clone()
                } else {
                    segment.clone()
                };
                if segment != "self" {
                    path.push(segment);
                }
                leaves.push(Leaf::Path { path, name });
            }
            _ => {
                self.position -= 1;
                self.fail("unsupported `use` tree");
            }
        }
    }
}

/// Renders predicate tokens with rustfmt spacing, so equal predicates compare equal however
/// they are wrapped.
fn canonical(tokens: &[Token]) -> String {
    let mut text = String::new();
    for token in tokens {
        match token {
            Token::Punct('=') => text.push_str(" = "),
            Token::Punct(',') => text.push_str(", "),
            token => text.push_str(&token.to_string()),
        }
    }
    text.replace(", )", ")")
}

fn tokenize(file: &str, source: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut chars = source.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            c if c.is_whitespace() => {}
            '/' if chars.peek() == Some(&'/') => while chars.next_if(|&c| c != '\n').is_some() {},
            '/' if chars.peek() == Some(&'*') => skip_block_comment(file, &mut chars),
            '"' => tokens.push(Token::Literal(string_literal(file, &mut chars))),
            ':' if chars.peek() == Some(&':') => {
                chars.next();
                tokens.push(Token::PathSep);
            }
            c if c == '_' || c.is_alphabetic() => {
                let mut ident = String::from(c);
                while let Some(&next) = chars.peek() {
                    if next != '_' && !next.is_alphanumeric() {
                        break;
                    }
                    ident.push(next);
                    chars.next();
                }
                tokens.push(Token::Ident(ident));
            }
            c => tokens.push(Token::Punct(c)),
        }
    }
    tokens
}

fn skip_block_comment(file: &str, chars: &mut Peekable<Chars<'_>>) {
    chars.next();
    let mut depth = 1_usize;
    while depth > 0 {
        match chars.next() {
            Some('*') if chars.peek() == Some(&'/') => {
                chars.next();
                depth -= 1;
            }
            Some('/') if chars.peek() == Some(&'*') => {
                chars.next();
                depth += 1;
            }
            Some(_) => {}
            None => panic!("{file}: unterminated block comment"),
        }
    }
}

fn string_literal(file: &str, chars: &mut Peekable<Chars<'_>>) -> String {
    let mut literal = String::from('"');
    loop {
        match chars.next() {
            Some('\\') => {
                literal.push('\\');
                literal.extend(chars.next());
            }
            Some('"') => {
                literal.push('"');
                return literal;
            }
            Some(c) => literal.push(c),
            None => panic!("{file}: unterminated string literal"),
        }
    }
}
