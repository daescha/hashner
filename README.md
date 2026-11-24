# hashner

hashner runs spaCy v3 CNN named-entity models in Rust and returns the same tokens and entities as spaCy.
It loads the weights by memory map in about 0.1 s and does not need Python at runtime.

hashner is an independent project and is not made or endorsed by Explosion, the authors of spaCy.

## Supported models

- spaCy v3 pipelines with a HashEmbed and MaxoutWindowEncoder `tok2vec` and a greedy transition-based `ner`.
- Static vectors, as in the `lg` models.
- Checked: `en_core_web_lg` 3.8.0.

Transformer pipelines, beam search and pipes other than the tokenizer and `ner` are not supported.

## Export a model

The export runs once, in Python, and writes `.npy` weights plus `index.json`:

```sh
uv run python export.py en_core_web_lg models/en_core_web_lg
```

## Use

```rust
let model = hashner::model::Model::load("models/en_core_web_lg")?;
```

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
