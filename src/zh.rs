use std::path::Path;

use crate::{Error, Segmenter, SegmenterFactory, Tok, words_to_toks};

// spaCy's ChineseTokenizer for the segmenters that need no model: "char", and "jieba" with the exported dict.txt.
pub(crate) fn factory(name: &str) -> Option<SegmenterFactory> {
    match name {
        "char" => Some(|_, _| Ok(Box::new(Char))),
        "jieba" => Some(jieba),
        _ => None,
    }
}

struct Char;

impl Segmenter for Char {
    fn segment<'a>(&self, text: &'a str) -> Vec<Tok<'a>> {
        let words: Vec<&str> = text.char_indices().map(|(i, c)| &text[i..i + c.len_utf8()]).collect();
        words_to_toks(text, &words)
    }
}

struct Jieba {
    jieba: jieba_rs::Jieba,
    joined: regex::Regex,
    skip: regex::Regex,
}

fn jieba(path: &Path, v: &serde_json::Value) -> Result<Box<dyn Segmenter>, Error> {
    let err = |e: &dyn std::fmt::Display| Error::from(format!("{}: {e}", path.display()));
    let dict = path.with_file_name(v["dict"].as_str().ok_or_else(|| err(&"dict is missing"))?);
    let f = std::fs::File::open(&dict).map_err(|e| err(&format!("{}: {e}", dict.display())))?;
    let jieba = jieba_rs::Jieba::with_dict(&mut std::io::BufReader::new(f)).map_err(|e| err(&format!("{}: {e}", dict.display())))?;
    Ok(Box::new(Jieba {
        jieba,
        joined: regex::Regex::new(r"\A[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)+%?\z").unwrap(),
        skip: regex::Regex::new(r"[a-zA-Z0-9]+(?:\.[0-9]+)?%?").unwrap(),
    }))
}

impl Segmenter for Jieba {
    // jieba-rs keeps runs like `qq.com` whole; Python jieba's re_skip splits them, so they are split back here.
    fn segment<'a>(&self, text: &'a str) -> Vec<Tok<'a>> {
        let mut words = vec![];
        for t in self.jieba.cut(text, true).into_iter().map(|t| t.word).filter(|w| !w.is_empty()) {
            if !self.joined.is_match(t) {
                words.push(t);
                continue;
            }
            let mut at = 0;
            for m in self.skip.find_iter(t) {
                words.extend([&t[at..m.start()], m.as_str()].into_iter().filter(|w| !w.is_empty()));
                at = m.end();
            }
            words.extend(Some(&t[at..]).filter(|w| !w.is_empty()));
        }
        words_to_toks(text, &words)
    }
}
