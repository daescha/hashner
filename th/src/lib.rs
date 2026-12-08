//! Thai for hashner: spaCy's Thai tokenizer (PyThaiNLP newmm) as a segmenter, and hashner's C ABI with it registered.
#![allow(clippy::missing_safety_doc)]
use std::ffi::c_char;
use std::path::Path;

use nlpo3::tokenizer::newmm::NewmmTokenizer;
use regex::Regex;

use hashner::ffi::{self, HashnerEntity, HashnerModel};
use hashner::{Error, Segmenter, Tok, words_to_toks};

/// spaCy's ThaiTokenizer: PyThaiNLP `word_tokenize` with engine newmm, its dictionary and `rejoin_formatted_num`.
pub struct Newmm {
    newmm: NewmmTokenizer,
    num: Regex,
}

impl Newmm {
    pub fn new(dict: &Path) -> Result<Newmm, String> {
        let newmm = NewmmTokenizer::new(&dict.to_string_lossy()).map_err(|e| format!("{}: {e}", dict.display()))?;
        Ok(Newmm {
            newmm,
            num: Regex::new(r"(\d+[\.,:])+\d+").unwrap(),
        })
    }

    pub fn words(&self, text: &str) -> Vec<String> {
        if text.is_empty() {
            return vec![];
        }
        let segs = self.newmm.segment(text).unwrap_or_else(|_| vec![text.to_string()]);
        rejoin_formatted_num(&self.num, segs)
    }
}

// PyThaiNLP's rejoin_formatted_num, with byte offsets in place of char offsets.
fn rejoin_formatted_num(num: &Regex, segs: Vec<String>) -> Vec<String> {
    let all = segs.concat();
    let mut ms = num.find_iter(&all);
    let mut out = Vec::with_capacity(segs.len());
    let mut segs = segs.into_iter().peekable();
    let mut pos = 0;
    let mut m = ms.next();
    while let (Some(mt), Some(_)) = (m, segs.peek()) {
        if pos >= mt.start() {
            let mut joined = String::new();
            while pos < mt.end() {
                let Some(s) = segs.next() else { break };
                pos += s.len();
                joined += &s;
            }
            if !joined.is_empty() {
                out.push(joined);
            }
            m = ms.next();
        } else {
            let s = segs.next().unwrap();
            pos += s.len();
            out.push(s);
        }
    }
    out.extend(segs);
    out
}

impl Segmenter for Newmm {
    fn segment<'a>(&self, text: &'a str) -> Vec<Tok<'a>> {
        let words = self.words(text);
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        if words.concat() != text {
            return words_to_toks(text, &words);
        }
        // spaCy builds the Doc with spaces=False, so every word, whitespace included, is a token.
        let (mut b, mut c) = (0, 0);
        words
            .iter()
            .map(|w| {
                let start = c;
                c += w.chars().count();
                b += w.len();
                Tok {
                    start,
                    end: c,
                    text: &text[b - w.len()..b],
                    norm: None,
                }
            })
            .collect()
    }
}

// Reads the `dict` that export.py writes, relative to tokenizer.json.
fn factory(path: &Path, v: &serde_json::Value) -> Result<Box<dyn Segmenter>, Error> {
    let dict = v["dict"]
        .as_str()
        .ok_or_else(|| Error::from(format!("{}: dict is missing", path.display())))?;
    Ok(Box::new(
        Newmm::new(&path.with_file_name(dict)).map_err(|e| format!("{}: {e}", path.display()))?,
    ))
}

pub fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| hashner::register_segmenter("newmm", factory));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejoins_formatted_numbers() {
        let num = Regex::new(r"(\d+[\.,:])+\d+").unwrap();
        let segs = [
            "เงิน",
            "1",
            ",",
            "234",
            "บาท",
            "19",
            ":",
            "32น",
            " ",
            "127",
            ".",
            "0",
            ".",
            "0",
            ".",
            "1",
        ];
        let got = rejoin_formatted_num(&num, segs.iter().map(|s| s.to_string()).collect());
        assert_eq!(got, ["เงิน", "1,234", "บาท", "19:32น", " ", "127.0.0.1"]);
    }
}
