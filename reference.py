# Writes spaCy tokens and entities for tests/parity.rs, one text per line: uv run python reference.py MODEL TEXTS OUT
import json
import sys

import spacy

DISABLE = ["tok2vec", "tagger", "morphologizer", "parser", "lemmatizer", "attribute_ruler"]
model_dir, texts, out = sys.argv[1:4]
nlp = spacy.load(model_dir, disable=DISABLE)
lines = [l.rstrip("\n") for l in open(texts, encoding="utf-8") if l.strip()]
rules = hasattr(nlp.tokenizer, "rules")
docs = [{"text": d.text, "tokens": [[t.text, t.idx] for t in d], "ents": [[e.start, e.end, e.label_] for e in d.ents]}
        | ({} if rules else {"norms": [t.norm_ for t in d]}) for d in nlp.pipe(lines)]
json.dump(docs, open(out, "w"), ensure_ascii=False)
print(len(docs), sum(len(d["ents"]) for d in docs))
