# hashner

hashner runs spaCy v3 CNN named-entity models in Rust and returns the same tokens and entities as spaCy.
It loads the weights by memory map in about 0.1 s and does not need Python at runtime.

hashner is an independent project and is not made or endorsed by Explosion, the authors of spaCy.

## Supported models

hashner runs spaCy v3 pipelines whose `ner` component has this shape:

- a greedy transition-based `ner` (`spacy.TransitionBasedParser`) with its own `spacy.Tok2Vec`;
- a `spacy.MultiHashEmbed` embedding over `NORM`, `PREFIX`, `SUFFIX` and `SHAPE`, with or without static vectors, including floret vectors;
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
| `fr_core_news_lg` 3.8.0 | 603 French | 603 / 603 |
| `xx_ent_wiki_sm` 3.8.0 | 503 Spanish | 503 / 503 |
| `ja_core_news_sm` 3.8.0 | 80 Japanese | 80 / 80 |
| `ja_core_news_lg` 3.8.0 | 80 Japanese | 80 / 80 |
| `ko_core_news_sm` 3.8.0 | 30 Korean | 30 / 30 |
| `ko_core_news_lg` 3.8.0 | 30 Korean | 30 / 30 |
| zh, `segmenter = "jieba"`, built by `tests/zh_pipeline.py` | 65 Chinese | 65 / 65 |
| th, built by `tests/th_pipeline.py` | 50 Thai | 50 / 50 |

CI repeats the check for each model on the texts in `tests/fixtures`.

## Pretrained PII models

These exports find PERSON, LOC and ORG with higher recall than the spaCy models they start from; the model cards hold the scores.

| Model | Size | Notes |
|---|---|---|
| [daescha/hashner-en-pii](https://huggingface.co/daescha/hashner-en-pii) | 407 MB | English, best precision and recall |
| [daescha/hashner-en-pii-small](https://huggingface.co/daescha/hashner-en-pii-small) | 6 MB | English, without static vectors, lower precision |
| [daescha/hashner-de-pii](https://huggingface.co/daescha/hashner-de-pii) | 585 MB | German, best precision |
| [daescha/hashner-de-pii-small](https://huggingface.co/daescha/hashner-de-pii-small) | 6 MB | German, without static vectors, lower precision |
| [daescha/hashner-es-pii](https://huggingface.co/daescha/hashner-es-pii) | 6 MB | Spanish, from `xx_ent_wiki_sm` |

```sh
hf download daescha/hashner-en-pii --local-dir models/hashner-en-pii
```

## Export a model

The export runs once, in Python, and writes `.npy` weights, `index.json` and `tokenizer.json`.
`export.py` and `reference.py` live in the repository and are not part of the crate package:

```sh
uv sync
uv pip install en_core_web_lg-3.8.0-py3-none-any.whl
uv run python export.py en_core_web_lg models/en_core_web_lg
```

## Japanese

spaCy's Japanese pipelines split words with Sudachi and set each token's `NORM` to Sudachi's normalized form.
The `hashner-ja` crate in `ja/` does the same with [sudachi.rs](https://github.com/WorksApplications/sudachi.rs) 0.7.0, the engine inside SudachiPy.
sudachi.rs is not on crates.io, so `hashner-ja` takes it from Git and is not published.
Call `hashner_ja::register()` before `Model::load`; `libhashner_ja` exports hashner's C ABI and registers Sudachi on the first model load.
`export.py` copies the `sudachidict_core` dictionary (about 200 MB) into the export as `system.dic`, so the tokens match the dictionary spaCy used.
hashner without `hashner-ja` fails to load a Japanese export and says so.

## Chinese

hashner runs Chinese pipelines whose tokenizer is spaCy's `ChineseTokenizer` with `segmenter = "jieba"` or `"char"`.
It splits words with [jieba-rs](https://github.com/messense/jieba-rs) and the jieba dictionary that `export.py` copies into the export as `jieba.txt`.
jieba-rs keeps runs such as `qq.com` whole, so hashner splits them back the way Python jieba does.
The shipped `zh_core_web_*` models use `pkuseg`, which hashner does not support; `export.py` refuses them.

## Thai

spaCy's Thai tokenizer splits words with PyThaiNLP's `word_tokenize`, which runs newmm and then rejoins formatted numbers such as `1,234.5`.
The `hashner-th` crate in `th/` does the same with the newmm of [nlpO3](https://github.com/PyThaiNLP/nlpo3) 2.0 and a port of that rejoin step.
nlpO3 2.0 is not on crates.io, so `hashner-th` takes it from Git and is not published.
Call `hashner_th::register()` before `Model::load`; `libhashner_th` exports hashner's C ABI and registers newmm on the first model load.
`export.py` writes PyThaiNLP's `thai_words()` dictionary into the export as `thai_words.txt`.
On 27,558 Thai texts, `hashner-th` gives the same tokens as spaCy's Thai tokenizer for every text.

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

## C ABI

The crate also builds `libhashner.so` and `libhashner.a`; `include/hashner.h` declares the functions:

| Function | Does |
|---|---|
| `hashner_model_load(dir, &err)` | Loads an export directory; returns `NULL` and sets `err` on failure |
| `hashner_entities(model, text, len, &out, &n, &err)` | Runs NER over `len` bytes of UTF-8; returns 0, or -1 with `err` set |
| `hashner_label(model, i)`, `hashner_label_count(model)` | Name the labels that `HashnerEntity.label` indexes |
| `hashner_entities_free(out, n)`, `hashner_model_free(model)`, `hashner_string_free(err)` | Free what the calls above return |

- `HashnerEntity.start` and `end` are char offsets, like `Entity`.
- The caller owns every `err` string and every entity array, and frees them with the matching function.
- Label strings belong to the model and live as long as it does.
- A loaded model is immutable, so any number of threads may call `hashner_entities` on it at once.
- Free a model only after every call on it returns.
- `hashner_entities` returns -1 for a `NULL` model or invalid UTF-8.
- The default `c-abi` feature exports the functions; `hashner-ja` and `hashner-th` turn it off and export them themselves.
- The `mimalloc` feature makes mimalloc the global allocator, which speeds up NER on long texts.

```sh
cargo build --release --features mimalloc
cc app.c -Iinclude -Ltarget/release -lhashner
```
