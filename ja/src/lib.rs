//! Japanese for hashner: spaCy's Sudachi tokenizer as a segmenter, and hashner's C ABI with it registered.
#![allow(clippy::missing_safety_doc)]
use std::path::Path;

use sudachi::analysis::stateful_tokenizer::StatefulTokenizer;
use sudachi::config::Config;
use sudachi::dic::dictionary::JapaneseDictionary;
use sudachi::prelude::{Mode, MorphemeList};

use hashner::ffi::{self, HashnerEntity, HashnerModel};
use hashner::{Error, Segmenter, Tok, is_space};
use std::ffi::c_char;

// Sudachi rejects inputs longer than this many bytes, so longer texts run in pieces cut after a line break.
const MAX: usize = u16::MAX as usize / 4 * 3;

/// spaCy's JapaneseTokenizer: SudachiPy with its default config, and the gap tokens of `get_dtokens_and_spaces`.
pub struct Sudachi {
    dict: JapaneseDictionary,
    mode: Mode,
}

impl Sudachi {
    /// Opens a Sudachi system dictionary for split mode A, B or C.
    pub fn new(mode: &str, dict: &Path) -> Result<Sudachi, String> {
        let mode = mode.parse().map_err(|e| format!("split mode {mode}: {e}"))?;
        let cfg = Config::new(None, None, Some(dict.into())).map_err(|e| e.to_string())?;
        let dict = JapaneseDictionary::from_cfg(&cfg).map_err(|e| format!("{}: {e}", dict.display()))?;
        Ok(Sudachi { dict, mode })
    }

    // Surface, normal form and whether Sudachi tags it 空白, after spaCy's merge of consecutive 空白 spaces.
    fn morphemes(&self, text: &str) -> Vec<(String, String, bool)> {
        let mut t = StatefulTokenizer::new(&self.dict, self.mode);
        let mut ml = MorphemeList::empty(&self.dict);
        let mut out: Vec<(String, String, bool)> = vec![];
        let mut rest = text;
        while !rest.is_empty() {
            let mut cut = rest.len();
            if cut > MAX {
                cut = (1..=MAX).rev().find(|&i| rest.is_char_boundary(i)).unwrap();
                cut = rest[..cut].rfind('\n').map_or(cut, |i| i + 1);
            }
            t.reset().push_str(&rest[..cut]);
            t.do_tokenize().expect("sudachi tokenizes inputs within its length limit");
            ml.collect_results(&mut t).expect("sudachi collects its own results");
            for m in ml.iter() {
                let s = m.surface().to_string();
                if s.is_empty() {
                    continue;
                }
                let pos = m.part_of_speech();
                let blank = s.chars().all(is_space) && pos[0] == "空白" && pos[1..4].iter().all(|p| p == "*");
                if !(blank && out.last().is_some_and(|p| p.2)) {
                    out.push((s, m.normalized_form().to_string(), blank));
                }
            }
            rest = &rest[cut..];
        }
        out
    }
}

impl Segmenter for Sudachi {
    fn segment<'a>(&self, text: &'a str) -> Vec<Tok<'a>> {
        let ms = self.morphemes(text);
        let space = |s: &str| !s.is_empty() && s.chars().all(is_space);
        let mut spans: Vec<(usize, usize, Option<String>)> = vec![];
        if ms.iter().all(|m| space(&m.0)) {
            if !ms.is_empty() {
                spans.push((0, text.len(), None));
            }
        } else {
            let mut pos = 0;
            for (i, (w, norm, _)) in ms.iter().enumerate() {
                if space(w) {
                    continue;
                }
                let Some(at) = text[pos..].find(w.as_str()) else { continue };
                if at > 0 {
                    spans.push((pos, pos + at, None));
                    pos += at;
                }
                spans.push((pos, pos + w.len(), Some(norm.clone())));
                pos += w.len();
                if ms.get(i + 1).is_some_and(|m| m.0 == " ") {
                    pos += 1;
                }
            }
            if pos < text.len() {
                spans.push((pos, text.len(), None));
            }
        }
        let (mut b, mut c) = (0, 0);
        spans
            .into_iter()
            .map(|(s, e, norm)| {
                c += text[b..s].chars().count();
                let start = c;
                c += text[s..e].chars().count();
                b = e;
                Tok {
                    start,
                    end: c,
                    text: &text[s..e],
                    norm: Some(norm.unwrap_or_else(|| text[s..e].to_string())),
                }
            })
            .collect()
    }
}

// Reads the `mode` and `dict` that export.py writes; `dict` is relative to tokenizer.json.
fn factory(path: &Path, v: &serde_json::Value) -> Result<Box<dyn Segmenter>, Error> {
    let field = |k: &str| {
        v[k].as_str()
            .ok_or_else(|| Error::from(format!("{}: {k} is missing", path.display())))
    };
    let dict = path.with_file_name(field("dict")?);
    Ok(Box::new(
        Sudachi::new(field("mode")?, &dict).map_err(|e| format!("{}: {e}", path.display()))?,
    ))
}

/// Registers Sudachi as the `sudachi` segmenter, so `hashner::Model::load` reads Japanese exports.
pub fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| hashner::register_segmenter("sudachi", factory));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hashner_model_load(dir: *const c_char, err: *mut *mut c_char) -> *mut HashnerModel {
    register();
    unsafe { ffi::hashner_model_load(dir, err) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hashner_model_free(m: *mut HashnerModel) {
    unsafe { ffi::hashner_model_free(m) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hashner_label_count(m: *const HashnerModel) -> u32 {
    unsafe { ffi::hashner_label_count(m) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hashner_label(m: *const HashnerModel, i: u32) -> *const c_char {
    unsafe { ffi::hashner_label(m, i) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hashner_entities(
    m: *const HashnerModel,
    text: *const u8,
    len: usize,
    out: *mut *mut HashnerEntity,
    n: *mut usize,
    err: *mut *mut c_char,
) -> i32 {
    unsafe { ffi::hashner_entities(m, text, len, out, n, err) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hashner_entities_free(e: *mut HashnerEntity, n: usize) {
    unsafe { ffi::hashner_entities_free(e, n) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hashner_string_free(s: *mut c_char) {
    unsafe { ffi::hashner_string_free(s) }
}
