use hashner::{Entity, Model};

// Needs NER_RS_MODEL (export.py output) and NER_RS_REFERENCE (reference.py output); skips without them.
#[test]
fn matches_spacy_given_its_tokens() {
    let (Ok(dir), Ok(path)) = (std::env::var("NER_RS_MODEL"), std::env::var("NER_RS_REFERENCE")) else {
        eprintln!("NER_RS_MODEL or NER_RS_REFERENCE unset, skipping");
        return;
    };
    register();
    let m = Model::load(&dir).unwrap();
    let docs: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let mut diffs = 0;
    for d in &docs {
        let toks: Vec<&str> = d["tokens"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap()).collect();
        let want: Vec<(usize, usize, String)> = d["ents"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| serde_json::from_value(e.clone()).unwrap())
            .collect();
        let got = match d["norms"].as_array() {
            Some(n) => m.ner_with_norms(&toks, &n.iter().map(|n| n.as_str().unwrap()).collect::<Vec<_>>()),
            None => m.ner(&toks),
        };
        if got != want {
            diffs += 1;
            eprintln!("DIFF {:?}\n  want={want:?}\n  got={got:?}", d["text"]);
        }
    }
    eprintln!("docs={} exact={}", docs.len(), docs.len() - diffs);
    assert_eq!(diffs, 0);
}

#[test]
fn matches_spacy_from_text() {
    let (Ok(dir), Ok(path)) = (std::env::var("NER_RS_MODEL"), std::env::var("NER_RS_REFERENCE")) else {
        eprintln!("NER_RS_MODEL or NER_RS_REFERENCE unset, skipping");
        return;
    };
    register();
    let m = Model::load(&dir).unwrap();
    let docs: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let (mut tok_diffs, mut ent_diffs) = (0, 0);
    for d in &docs {
        let text = d["text"].as_str().unwrap();
        let want_toks: Vec<(&str, usize)> = d["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| (t[0].as_str().unwrap(), t[1].as_u64().unwrap() as usize))
            .collect();
        let toks = m.tokenizer.tokenize(text);
        let got_toks: Vec<(&str, usize)> = toks.iter().map(|t| (t.text, t.start)).collect();
        if got_toks != want_toks {
            tok_diffs += 1;
            eprintln!("TOKENS {text:?}\n  want={want_toks:?}\n  got ={got_toks:?}");
        }
        let char_end = |(s, i): (&str, usize)| i + s.chars().count();
        let want: Vec<(usize, usize, String)> = d["ents"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                let (s, e2) = (e[0].as_u64().unwrap() as usize, e[1].as_u64().unwrap() as usize);
                (want_toks[s].1, char_end(want_toks[e2 - 1]), e[2].as_str().unwrap().to_string())
            })
            .collect();
        let got: Vec<_> = m
            .entities(text)
            .into_iter()
            .map(|Entity { start, end, label }| (start, end, label))
            .collect();
        if got != want {
            ent_diffs += 1;
            eprintln!("ENTS {text:?}\n  want={want:?}\n  got ={got:?}");
        }
    }
    eprintln!(
        "docs={} tokens exact={} ents exact={}",
        docs.len(),
        docs.len() - tok_diffs,
        docs.len() - ent_diffs
    );
    assert_eq!((tok_diffs, ent_diffs), (0, 0));
}

#[test]
fn load_names_the_missing_file() {
    let e = Model::load("/nonexistent").err().unwrap();
    assert!(e.to_string().starts_with("/nonexistent/index.json: "), "{e}");
}
