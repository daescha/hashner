# Writes NER weights as .npy files plus index.json for ner: uv run python export.py MODEL OUT
import json
import os
import shutil
import sys

import re._constants as rc
import re._parser as rp

import numpy as np
import spacy
from spacy.attrs import NORM
from spacy.lang.norm_exceptions import BASE_NORMS
from spacy.symbols import IDS

DISABLE = ["tok2vec", "tagger", "morphologizer", "parser", "lemmatizer", "attribute_ruler"]
model_dir, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
nlp = spacy.load(model_dir, disable=DISABLE)
ner = nlp.get_pipe("ner")
m = ner.model
cfg = nlp.config["components"]["ner"]
t2v = cfg["model"].get("tok2vec", {})
attrs = t2v.get("embed", {}).get("attrs", [])
checks = {
    "the ner factory is not the greedy 'ner'": cfg["factory"] != "ner",
    "the ner model is not spacy.TransitionBasedParser": not cfg["model"]["@architectures"].startswith("spacy.TransitionBasedParser."),
    "the ner model has use_upper = false": not cfg["model"].get("use_upper", True),
    "the ner model has no own spacy.Tok2Vec (listener or transformer)": not t2v.get("@architectures", "").startswith("spacy.Tok2Vec."),
    "the embedding is not spacy.MultiHashEmbed": not t2v.get("embed", {}).get("@architectures", "").startswith("spacy.MultiHashEmbed."),
    "the encoder is not spacy.MaxoutWindowEncoder": not t2v.get("encode", {}).get("@architectures", "").startswith("spacy.MaxoutWindowEncoder."),
    f"embedding attrs {attrs} are not a subset of NORM, PREFIX, SUFFIX, SHAPE": not set(attrs) <= {"NORM", "PREFIX", "SUFFIX", "SHAPE"},
}
for why, bad in checks.items():
    if bad:
        sys.exit(f"{model_dir}: unsupported, {why}")
idx = {}


def save(name, a, dtype="<f4"):
    a = np.ascontiguousarray(np.asarray(a, dtype=dtype))
    np.save(f"{out}/{name}.npy", a)
    idx[name] = list(a.shape)


he, mo, ln, lin = [], [], [], []
for layer in m.walk():
    if layer.name == "hashembed":
        he.append(layer)
    elif layer.name == "maxout":
        mo.append(layer)
    elif layer.name == "layernorm":
        ln.append(layer)
    elif layer.name == "linear":
        lin.append(layer)
    elif layer.name == "static_vectors":
        save("static_W", layer.get_param("W"))
    elif layer.name == "precomputable_affine":
        for p in "W", "b", "pad":
            save(f"lower_{p}", layer.get_param(p))
seeds = []
for i, l in enumerate(he):
    save(f"embed{i}_E", l.get_param("E"))
    seeds.append(int(l.attrs["seed"]))
for i, (a, b) in enumerate(zip(mo, ln)):
    save(f"maxout{i}_W", a.get_param("W"))
    save(f"maxout{i}_b", a.get_param("b"))
    save(f"ln{i}_G", b.get_param("G"))
    save(f"ln{i}_b", b.get_param("b"))
upper = [l for l in lin if l.get_param("W").shape[0] == ner.moves.n_moves][0]
proj = [l for l in lin if l is not upper][0]
save("proj_W", proj.get_param("W"))
save("proj_b", proj.get_param("b"))
save("upper_W", upper.get_param("W"))
save("upper_b", upper.get_param("b"))

v = nlp.vocab.vectors
floret = {k: getattr(v, k) for k in ("minn", "maxn", "hash_count", "hash_seed", "bow", "eow")} if v.mode == "floret" else None
if "static_W" in idx:
    if v.attr != 65:
        sys.exit(f"{model_dir}: unsupported, static vectors keyed on attr {v.attr}, not ORTH")
    keys = np.array(list(v.key2row.keys()), dtype=np.uint64)
    rows = np.array([v.key2row[k] for k in keys.tolist()], dtype=np.int32)
    o = np.argsort(keys)
    save("vec_keys", keys[o], "<u8")
    save("vec_rows", rows[o], "<i4")
    np.save(f"{out}/vectors.npy", np.ascontiguousarray(v.data, dtype="<f4"))

lk = nlp.vocab.lookups
lex_norm = {str(k): v for k, v in lk.get_table("lexeme_norm").items()} if lk.has_table("lexeme_norm") else {}
special = {}
for orth, toks in getattr(nlp.tokenizer, "rules", {}).items():
    t = toks[0]
    if len(toks) == 1 and t.get(65, t.get("ORTH")) == orth and (NORM in t or "NORM" in t):
        special[orth] = t.get(NORM, t.get("NORM"))
mv = ner.moves
moves = [mv.get_class_name(i) for i in range(mv.n_moves)]
json.dump({"format": 3 if floret else 2, "arrays": idx, "attrs": attrs, "seeds": seeds, "moves": moves, "lex_norm_hashed": lex_norm, "base_norms": BASE_NORMS, "special_norms": special, "symbols": {k: v for k, v in IDS.items() if k}}
          | ({"floret": floret} if floret else {}), open(f"{out}/index.json", "w"), ensure_ascii=False)
print(json.dumps(idx), seeds, len(lex_norm), len(special))


def esc(c):
    return chr(c) if chr(c).isascii() and chr(c).isalnum() else f"\\x{{{c:x}}}"


CATS = {rc.CATEGORY_DIGIT: r"\p{Nd}", rc.CATEGORY_NOT_DIGIT: r"\P{Nd}", rc.CATEGORY_WORD: r"\p{L}\p{N}_",
        rc.CATEGORY_SPACE: r"\s\x1c-\x1f"}


def rx(items, loose=False):
    # Re-emits a parsed Python pattern for fancy-regex; loose drops lookarounds to give a superset for the regex crate.
    out = ""
    for op, av in items:
        if op is rc.LITERAL:
            out += esc(av)
        elif op is rc.NOT_LITERAL:
            out += f"[^{esc(av)}]"
        elif op is rc.ANY:
            out += "."
        elif op is rc.IN:
            neg, body = "", ""
            for o, a in av:
                if o is rc.NEGATE:
                    neg = "^"
                elif o is rc.LITERAL:
                    body += esc(a)
                elif o is rc.RANGE:
                    body += f"{esc(a[0])}-{esc(a[1])}"
                elif o is rc.CATEGORY and a in CATS:
                    body += CATS[a]
                elif o is rc.CATEGORY and a in (rc.CATEGORY_NOT_WORD, rc.CATEGORY_NOT_SPACE):
                    body += {rc.CATEGORY_NOT_WORD: r"[^\p{L}\p{N}_]", rc.CATEGORY_NOT_SPACE: r"[^\s\x1c-\x1f]"}[a]
                else:
                    raise ValueError((o, a))
            out += f"[{neg}{body}]"
        elif op is rc.BRANCH:
            out += "(?:" + "|".join(rx(b, loose) for b in av[1]) + ")"
        elif op is rc.SUBPATTERN:
            _, add, dele, sub = av
            if dele or add & ~rc.SRE_FLAG_UNICODE & ~rc.SRE_FLAG_IGNORECASE:
                raise ValueError(av)
            out += ("(?i:" if add & rc.SRE_FLAG_IGNORECASE else "(?:") + rx(sub, loose) + ")"
        elif op in (rc.MAX_REPEAT, rc.MIN_REPEAT):
            lo, hi, sub = av
            out += "(?:" + rx(sub, loose) + ")" + ("{%d,}" % lo if hi is rc.MAXREPEAT else "{%d,%d}" % (lo, hi))
            out += "?" if op is rc.MIN_REPEAT else ""
        elif op is rc.AT:
            out += {rc.AT_BEGINNING: r"\A", rc.AT_BEGINNING_STRING: r"\A", rc.AT_END: r"\n?\z" if loose else r"(?=\n?\z)",
                    rc.AT_END_STRING: r"\z"}[av]
        elif op in (rc.ASSERT, rc.ASSERT_NOT):
            d, sub = av
            if loose:
                continue
            out += "(?" + ("<" if d < 0 else "") + ("=" if op is rc.ASSERT else "!") + rx(sub) + ")"
        elif op is rc.CATEGORY:
            out += "[" + CATS[av] + "]"
        else:
            raise ValueError((op, av))
    return out


def conv(f, anchor=""):
    pat = f.__self__
    if pat.flags & ~(rc.SRE_FLAG_UNICODE | rc.SRE_FLAG_IGNORECASE):
        raise ValueError(pat.flags)
    anchor = ("(?i)" if pat.flags & rc.SRE_FLAG_IGNORECASE else "") + anchor
    return {k: anchor + rx(rp.parse(pat.pattern, pat.flags), k == "loose") for k in ("exact", "loose")}


tok = nlp.tokenizer
if type(tok).__name__ == "JapaneseTokenizer":
    import sudachidict_core

    shutil.copyfile(os.path.join(os.path.dirname(sudachidict_core.__file__), "resources", "system.dic"), f"{out}/system.dic")
    json.dump({"segmenter": "sudachi", "mode": tok.split_mode or "A", "dict": "system.dic"}, open(f"{out}/tokenizer.json", "w"))
    sys.exit()
if type(tok).__name__ == "ThaiTokenizer":
    from pythainlp.corpus import thai_words

    open(f"{out}/thai_words.txt", "w", encoding="utf-8").write("".join(w + "\n" for w in sorted(thai_words())))
    json.dump({"segmenter": "newmm", "dict": "thai_words.txt"}, open(f"{out}/tokenizer.json", "w"))
    sys.exit()
if type(tok).__name__ == "ChineseTokenizer":
    seg = {"segmenter": tok.segmenter}
    if tok.segmenter == "jieba":
        import jieba

        shutil.copyfile(jieba.dt.dictionary or os.path.join(os.path.dirname(jieba.__file__), "dict.txt"), f"{out}/jieba.txt")
        seg["dict"] = "jieba.txt"
    elif tok.segmenter != "char":
        sys.exit(f"{model_dir}: unsupported, Chinese segmenter {tok.segmenter}")
    json.dump(seg, open(f"{out}/tokenizer.json", "w"))
    sys.exit()
assert tok.faster_heuristics
rules = {k: [t.get(65, t.get("ORTH")) for t in v] for k, v in tok.rules.items()}
json.dump({"prefix": conv(tok.prefix_search), "suffix": conv(tok.suffix_search), "infix": conv(tok.infix_finditer),
           "url": conv(tok.url_match, r"\A"), "rules": rules}
          | ({"token_match": conv(tok.token_match, r"\A")} if tok.token_match else {}), open(f"{out}/tokenizer.json", "w"), ensure_ascii=False)
