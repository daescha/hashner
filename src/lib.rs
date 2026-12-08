//! Runs spaCy v3 CNN named-entity models without Python, with the same tokens and entities as spaCy.
pub mod ffi;
pub mod model;
mod zh;

use std::path::Path;

use fancy_regex::Regex;
use rustc_hash::{FxHashMap, FxHashSet};

pub use model::Model;

type Span = (usize, usize);

/// An error from loading a tokenizer or model export; the message names the file and the problem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<String> for Error {
    fn from(s: String) -> Error {
        Error(s)
    }
}

/// A named entity; `start` and `end` are char offsets into the text, as spaCy's `start_char` and `end_char`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Entity {
    pub start: usize,
    pub end: usize,
    pub label: String,
}

/// A token: char offsets `start` and `end`, its `text` slice, and the segmenter's `norm` that spaCy uses as `NORM`.
pub struct Tok<'a> {
    pub start: usize,
    pub end: usize,
    pub text: &'a str,
    pub norm: Option<String>,
}

/// spaCy's `get_words_and_spaces`: words found in order in the text, with whitespace gaps as tokens.
pub fn words_to_toks<'a>(text: &'a str, words: &[&str]) -> Vec<Tok<'a>> {
    let space = |w: &str| !w.is_empty() && w.chars().all(is_space);
    let mut spans = vec![];
    let mut pos = 0;
    for w in words.iter().filter(|w| !space(w)) {
        let Some(at) = text[pos..].find(w) else { continue };
        if at > 0 {
            spans.push((pos, pos + at));
        }
        spans.push((pos + at, pos + at + w.len()));
        pos += at + w.len();
        if text[pos..].starts_with(' ') {
            pos += 1;
        }
    }
    if pos < text.len() {
        spans.push((pos, text.len()));
    }
    let (mut b, mut c) = (0, 0);
    spans
        .into_iter()
        .map(|(s, e)| {
            c += text[b..s].chars().count();
            let start = c;
            c += text[s..e].chars().count();
            b = e;
            Tok {
                start,
                end: c,
                text: &text[s..e],
                norm: None,
            }
        })
        .collect()
}

/// Python's `str.isspace`, which spaCy's tokenizer and `Token.is_space` use.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// A tokenizer regex as export.py writes it: the exact pattern and a looser prefilter.
#[derive(serde::Deserialize)]
pub struct Pattern {
    pub exact: String,
    pub loose: String,
}

// The loose regex matches a superset of the exact one, so it skips the slow fancy-regex search on most strings.
struct Pat {
    exact: Regex,
    loose: regex::Regex,
}

impl Pat {
    // French token_match is a list of whole words over a megabyte long, beyond the regex crate's default size limit.
    fn new(p: &Pattern) -> Result<Pat, Error> {
        const LIMIT: usize = 1 << 30;
        Ok(Pat {
            exact: fancy_regex::RegexBuilder::new(&p.exact)
                .delegate_size_limit(LIMIT)
                .build()
                .map_err(|e| format!("tokenizer pattern: {e}"))?,
            loose: regex::RegexBuilder::new(&p.loose)
                .size_limit(LIMIT)
                .build()
                .map_err(|e| format!("tokenizer pattern: {e}"))?,
        })
    }

    fn find<'a>(&self, s: &'a str) -> Option<fancy_regex::Match<'a>> {
        self.loose.is_match(s).then(|| self.exact.find(s).ok().flatten()).flatten()
    }
}

/// The contents of tokenizer.json: affix and URL patterns plus the special-case rules.
#[derive(serde::Deserialize)]
pub struct Rules {
    pub prefix: Pattern,
    pub suffix: Pattern,
    pub infix: Pattern,
    pub url: Pattern,
    #[serde(default)]
    pub token_match: Option<Pattern>,
    pub rules: FxHashMap<String, Vec<String>>,
}

/// spaCy's tokenizer as export.py writes it to tokenizer.json: affix rules or a registered word segmenter.
pub struct Tokenizer(Kind);

enum Kind {
    Rules(Box<RuleTokenizer>),
    Segmenter(Box<dyn Segmenter>),
}

/// A word segmenter that replaces the affix rules, as spaCy's Japanese tokenizer does.
pub trait Segmenter: Send + Sync {
    fn segment<'a>(&self, text: &'a str) -> Vec<Tok<'a>>;
}

/// Builds a segmenter from the tokenizer.json path and its parsed contents.
pub type SegmenterFactory = fn(&Path, &serde_json::Value) -> Result<Box<dyn Segmenter>, Error>;

static SEGMENTERS: std::sync::RwLock<Vec<(String, SegmenterFactory)>> = std::sync::RwLock::new(Vec::new());

/// Registers the factory for tokenizer.json files whose `segmenter` field is `name`, replacing an earlier one.
pub fn register_segmenter(name: &str, f: SegmenterFactory) {
    let mut r = SEGMENTERS.write().unwrap_or_else(|e| e.into_inner());
    r.retain(|(n, _)| n != name);
    r.push((name.to_string(), f));
}

// Spans are byte ranges until tokenize returns.
struct RuleTokenizer {
    prefix: Pat,
    suffix: Pat,
    infix: Pat,
    url: Pat,
    token_match: Option<Pat>,
    rules: FxHashMap<String, Vec<String>>,
    phrases: FxHashMap<String, Vec<Vec<String>>>,
}

impl Tokenizer {
    /// Loads the tokenizer.json that export.py writes; a `segmenter` file needs its factory registered first.
    pub fn load(path: impl AsRef<Path>) -> Result<Tokenizer, Error> {
        let path = path.as_ref();
        let err = |e: &dyn std::fmt::Display| Error(format!("{}: {e}", path.display()));
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).map_err(|e| err(&e))?).map_err(|e| err(&e))?;
        let Some(name) = v.get("segmenter") else {
            return Tokenizer::new(serde_json::from_value(v).map_err(|e| err(&e))?);
        };
        let name = name.as_str().unwrap_or_default();
        let f = SEGMENTERS
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(n, _)| n == name)
            .map(|x| x.1)
            .or_else(|| zh::factory(name));
        let f = f.ok_or_else(|| err(&format!("segmenter {name:?} is not registered; see hashner::register_segmenter")))?;
        Ok(Tokenizer(Kind::Segmenter(f(path, &v)?)))
    }

    /// Builds a tokenizer from parsed rules.
    pub fn new(r: Rules) -> Result<Tokenizer, Error> {
        Ok(Tokenizer(Kind::Rules(Box::new(RuleTokenizer::new(r)?))))
    }

    /// Splits text into spaCy's tokens.
    pub fn tokenize<'a>(&self, text: &'a str) -> Vec<Tok<'a>> {
        match &self.0 {
            Kind::Rules(t) => t.tokenize(text),
            Kind::Segmenter(t) => t.segment(text),
        }
    }
}

impl RuleTokenizer {
    fn new(r: Rules) -> Result<RuleTokenizer, Error> {
        let mut t = RuleTokenizer {
            prefix: Pat::new(&r.prefix)?,
            suffix: Pat::new(&r.suffix)?,
            infix: Pat::new(&r.infix)?,
            url: Pat::new(&r.url)?,
            token_match: r.token_match.as_ref().map(Pat::new).transpose()?,
            rules: r.rules,
            phrases: FxHashMap::default(),
        };
        let mut seen = FxHashSet::default();
        for k in t.rules.keys() {
            if t.prefix_len(k) == 0 && t.infixes(k).is_empty() && t.suffix_len(k) == 0 && !k.contains(' ') {
                continue;
            }
            let p: Vec<String> = t.tokenize_affixes(k, false).iter().map(|&(s, e)| k[s..e].to_string()).collect();
            if !p.is_empty() && seen.insert(p.clone()) {
                t.phrases.entry(p[0].clone()).or_default().push(p);
            }
        }
        Ok(t)
    }

    fn tokenize<'a>(&self, text: &'a str) -> Vec<Tok<'a>> {
        let spans = self.apply_special_cases(text, self.tokenize_affixes(text, true));
        let (mut b, mut c) = (0, 0);
        let mut char_at = |to: usize| {
            c += text[b..to].chars().count();
            b = to;
            c
        };
        spans
            .iter()
            .map(|&(s, e)| Tok {
                start: char_at(s),
                end: char_at(e),
                text: &text[s..e],
                norm: None,
            })
            .collect()
    }

    fn is_token(&self, s: &str) -> bool {
        self.token_match.as_ref().is_some_and(|p| p.find(s).is_some())
    }

    fn prefix_len(&self, s: &str) -> usize {
        match self.prefix.find(s) {
            Some(m) => s.char_indices().nth(m.as_str().chars().count()).map_or(s.len(), |x| x.0),
            _ => 0,
        }
    }

    // Python takes the match length from the end of the string, also when `$` matched before a final newline.
    fn suffix_len(&self, s: &str) -> usize {
        match self.suffix.find(s) {
            Some(m) if !m.as_str().is_empty() => s.len() - s.char_indices().rev().nth(m.as_str().chars().count() - 1).map_or(0, |x| x.0),
            _ => 0,
        }
    }

    fn infixes(&self, s: &str) -> Vec<Span> {
        if !self.infix.loose.is_match(s) {
            return vec![];
        }
        self.infix
            .exact
            .find_iter(s)
            .filter_map(Result::ok)
            .map(|m| (m.start(), m.end()))
            .collect()
    }

    fn push_rule(&self, mut p: usize, r: &[String], out: &mut Vec<Span>) {
        for o in r {
            out.push((p, p + o.len()));
            p += o.len();
        }
    }

    fn tokenize_affixes(&self, text: &str, specials: bool) -> Vec<Span> {
        let mut out = vec![];
        let Some(c0) = text.chars().next() else { return out };
        let (mut in_ws, mut start) = (is_space(c0), 0);
        for (b, c) in text.char_indices() {
            if is_space(c) != in_ws {
                if start < b {
                    self.span(text, start, b, specials, &mut out);
                }
                start = if c == ' ' { b + 1 } else { b };
                in_ws = !in_ws;
            }
        }
        if start < text.len() {
            self.span(text, start, text.len(), specials, &mut out);
        }
        out
    }

    fn span(&self, text: &str, s: usize, e: usize, specials: bool, out: &mut Vec<Span>) {
        if specials && let Some(r) = self.rules.get(&text[s..e]) {
            return self.push_rule(s, r, out);
        }
        let (mut pre, mut suf) = (vec![], vec![]);
        let (ms, me) = self.split_affixes(text, s, e, specials, &mut pre, &mut suf);
        out.extend(pre);
        let m = &text[ms..me];
        if m.is_empty() {
        } else if specials && let Some(r) = self.rules.get(m) {
            self.push_rule(ms, r, out);
        } else if self.is_token(m) || self.url.find(m).is_some() {
            out.push((ms, me));
        } else {
            let mut st = 0;
            for (a, b) in self.infixes(m) {
                if a == 0 {
                    continue;
                }
                if a != st {
                    out.push((ms + st, ms + a));
                }
                if a != b {
                    out.push((ms + a, ms + b));
                }
                st = b;
            }
            if st < m.len() {
                out.push((ms + st, me));
            }
        }
        out.extend(suf.into_iter().rev());
    }

    fn split_affixes(&self, text: &str, mut s: usize, mut e: usize, specials: bool, pre: &mut Vec<Span>, suf: &mut Vec<Span>) -> Span {
        let mut last = usize::MAX;
        while s < e && e - s != last {
            let st = &text[s..e];
            if self.is_token(st) || specials && self.rules.contains_key(st) {
                break;
            }
            last = st.len();
            let pl = self.prefix_len(st);
            if pl > 0 && pl < st.len() && specials && self.rules.contains_key(&st[pl..]) {
                pre.push((s, s + pl));
                s += pl;
                break;
            }
            let sl = self.suffix_len(&st[pl..]);
            if sl > 0 && sl < st.len() && specials && self.rules.contains_key(&st[..st.len() - sl]) {
                suf.push((e - sl, e));
                e -= sl;
                break;
            }
            if pl > 0 && sl > 0 && pl + sl <= st.len() {
                pre.push((s, s + pl));
                suf.push((e - sl, e));
                (s, e) = (s + pl, e - sl);
            } else if pl > 0 {
                pre.push((s, s + pl));
                s += pl;
            } else if sl > 0 {
                suf.push((e - sl, e));
                e -= sl;
            }
        }
        (s, e)
    }

    // spaCy's PhraseMatcher pass: special cases that span several affix-split tokens replace them, longest first.
    fn apply_special_cases(&self, text: &str, toks: Vec<Span>) -> Vec<Span> {
        let orth = |i: usize| &text[toks[i].0..toks[i].1];
        let mut matches = vec![];
        for i in 0..toks.len() {
            for p in self.phrases.get(orth(i)).into_iter().flatten() {
                if i + p.len() <= toks.len() && p.iter().enumerate().all(|(j, o)| orth(i + j) == o) {
                    matches.push((i, i + p.len()));
                }
            }
        }
        if matches.is_empty() {
            return toks;
        }
        matches.sort_by(|a, b| (a.1 - a.0).cmp(&(b.1 - b.0)).then(b.0.cmp(&a.0)));
        let (mut seen, mut kept) = (vec![false; toks.len()], vec![]);
        for &(a, b) in matches.iter().rev() {
            if !seen[a] && !seen[b - 1] {
                kept.push((a, b));
            }
            seen[a..b].fill(true);
        }
        kept.sort();
        let (mut out, mut i) = (vec![], 0);
        for (a, b) in kept {
            out.extend_from_slice(&toks[i..a]);
            match self.rules.get(&text[toks[a].0..toks[b - 1].1]) {
                Some(r) => self.push_rule(toks[a].0, r, &mut out),
                None => out.extend_from_slice(&toks[a..b]),
            }
            i = b;
        }
        out.extend_from_slice(&toks[i..]);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitespace_runs_match_spacy() {
        let never = || Pattern {
            exact: r"x\Ay".into(),
            loose: r"x\Ay".into(),
        };
        let t = Tokenizer::new(Rules {
            prefix: never(),
            suffix: never(),
            infix: never(),
            url: never(),
            token_match: None,
            rules: FxHashMap::default(),
        })
        .unwrap();
        let text = "😀 a  b\t\tc \n d ";
        let got: Vec<_> = t.tokenize(text).iter().map(|t| (t.text, t.start, t.end)).collect();
        assert_eq!(
            got,
            [
                ("😀", 0, 1),
                ("a", 2, 3),
                (" ", 4, 5),
                ("b", 5, 6),
                ("\t\t", 6, 8),
                ("c", 8, 9),
                ("\n ", 10, 12),
                ("d", 12, 13)
            ]
        );
        assert!(t.tokenize("").is_empty());
        assert_eq!(t.tokenize(" x").iter().map(|t| t.text).collect::<Vec<_>>(), [" ", "x"]);
    }

    struct Chars;

    impl Segmenter for Chars {
        fn segment<'a>(&self, text: &'a str) -> Vec<Tok<'a>> {
            text.char_indices()
                .enumerate()
                .map(|(i, (b, c))| Tok {
                    start: i,
                    end: i + 1,
                    text: &text[b..b + c.len_utf8()],
                    norm: None,
                })
                .collect()
        }
    }

    #[test]
    fn loads_a_registered_segmenter() {
        let dir = std::env::temp_dir().join(format!("hashner-seg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tokenizer.json");
        std::fs::write(&path, r#"{"segmenter": "chars-test"}"#).unwrap();
        let e = Tokenizer::load(&path).err().unwrap();
        assert!(e.to_string().contains("\"chars-test\" is not registered"), "{e}");
        register_segmenter("chars-test", |_, _| Ok(Box::new(Chars)));
        let got: Vec<_> = Tokenizer::load(&path).unwrap().tokenize("日本").iter().map(|t| t.text).collect();
        assert_eq!(got, ["日", "本"]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn char_segmenter_keeps_spacy_whitespace() {
        let path = std::env::temp_dir().join(format!("hashner-char-{}.json", std::process::id()));
        std::fs::write(&path, r#"{"segmenter": "char"}"#).unwrap();
        let got: Vec<_> = Tokenizer::load(&path)
            .unwrap()
            .tokenize(" 中 a  文")
            .iter()
            .map(|t| (t.text, t.start))
            .collect();
        assert_eq!(got, [(" ", 0), ("中", 1), ("a", 3), (" ", 5), ("文", 6)]);
        std::fs::remove_file(path).unwrap();
    }
}
