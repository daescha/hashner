# hashner

hashner runs spaCy v3 CNN named-entity models in Rust and returns the same tokens and entities as spaCy.
It loads the weights by memory map in about 0.1 s and does not need Python at runtime.

hashner is an independent project and is not made or endorsed by Explosion, the authors of spaCy.

## Supported models

hashner runs spaCy v3 pipelines whose `ner` component has this shape:

- a greedy transition-based `ner` (`spacy.TransitionBasedParser`) with its own `spacy.Tok2Vec`;
- a `spacy.MultiHashEmbed` embedding over `NORM`, `PREFIX`, `SUFFIX` and `SHAPE`, with or without static vectors;
- a `spacy.MaxoutWindowEncoder` encoder of any width, depth and window size.

`export.py` exits with an error for other models, such as `beam_ner`, a `ner` that listens to a shared `tok2vec`, or transformer pipelines.
hashner runs only the tokenizer and `ner`; it ignores the other pipes.

These models give the same tokens and entities as spaCy 3.8 on the checked texts:

| Model | Texts | Tokens and entities equal to spaCy |
|---|---|---|
| `en_core_web_sm` 3.8.0 | 838 English | 838 / 838 |
| `en_core_web_md` 3.8.0 | 838 English | 838 / 838 |
| `en_core_web_lg` 3.8.0 | 838 English | 838 / 838 |
| `de_core_news_lg` 3.8.0 | 532 German | 532 / 532 |
| `xx_ent_wiki_sm` 3.8.0 | 503 Spanish | 503 / 503 |

CI repeats the check for each model on the texts in `tests/fixtures`.

## Export a model

The export runs once, in Python, and writes `.npy` weights, `index.json` and `tokenizer.json`.
`export.py` and `reference.py` live in the repository and are not part of the crate package:

```sh
uv sync
uv pip install en_core_web_lg-3.8.0-py3-none-any.whl
uv run python export.py en_core_web_lg models/en_core_web_lg
```

## Use

```rust
let model = hashner::Model::load("models/en_core_web_lg")?;
for e in model.entities("Maria Lopez flew from Chicago to Berlin.") {
    println!("{}..{} {}", e.start, e.end, e.label);
}
```

`Entity::start` and `Entity::end` are char offsets into the text, like spaCy's `start_char` and `end_char`.
For text that is already split into tokens, `Model::ner` takes the tokens and returns token index ranges with labels.
`Model::load` returns a `hashner::Error` that names the file and the problem.
The weights stay memory-mapped while the `Model` lives, so do not change the export files while it runs.

## Parity tests

`reference.py` writes spaCy's tokens and entities for a text file with one text per line.
The parity tests compare hashner against that output and skip when the variables are unset:

```sh
uv run python reference.py en_core_web_lg texts.txt reference.json
NER_RS_MODEL=models/en_core_web_lg NER_RS_REFERENCE=reference.json cargo test --release
```

## Benchmark

`en_core_web_lg` on 547 English texts, one CPU, entities identical to spaCy:

| | chars/s, 1 thread | p50 / p99 ms | RSS |
|---|---|---|---|
| spaCy, one text per call | 26.8k | 3.2 / 11.0 | 1.2 GB |
| spaCy, `nlp.pipe` batch 32 | 90.3k | | 1.2 GB |
| hashner | 80.5k | 0.9 / 3.9 | 104 MB |
