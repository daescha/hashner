# Trains a small zh pipeline with segmenter="jieba" for the zh parity row: uv run python tests/zh_pipeline.py OUT
import random
import sys

import spacy
from spacy.training import Example
from spacy.util import fix_random_seed

CONFIG = """
[nlp]
lang = "zh"
pipeline = ["ner"]

[nlp.tokenizer]
@tokenizers = "spacy.zh.ChineseTokenizer"
segmenter = "jieba"

[components]

[components.ner]
factory = "ner"

[components.ner.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "ner"
extra_state_tokens = false
hidden_width = 64
maxout_pieces = 2
use_upper = true

[components.ner.model.tok2vec]
@architectures = "spacy.Tok2Vec.v2"

[components.ner.model.tok2vec.embed]
@architectures = "spacy.MultiHashEmbed.v2"
width = 96
attrs = ["NORM", "PREFIX", "SUFFIX", "SHAPE"]
rows = [5000, 1000, 2500, 2500]
include_static_vectors = false

[components.ner.model.tok2vec.encode]
@architectures = "spacy.MaxoutWindowEncoder.v2"
width = 96
depth = 4
window_size = 1
maxout_pieces = 3
"""

r = random.Random(3)
SUR, GIV = "王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗", "伟芳娜敏静丽强磊军洋勇艳杰娟涛明超秀"
CITY = ["北京", "上海", "深圳", "杭州", "成都", "南京", "广州", "武汉"]
ORG = ["阿里巴巴", "腾讯", "华为", "中国银行", "北京大学", "小米公司"]
TMPL = ["{P}在{G}工作。", "{P}于去年加入{O}。", "{O}总部位于{G}。", "{P}和{P}昨天去了{G}。", "记者从{O}获悉，{P}将前往{G}。", "{P}的电话是13812345678。"]


def example(nlp):
    text, ents = "", []
    for part in r.choice(TMPL).replace("{", "|{").replace("}", "}|").split("|"):
        label = {"{P}": "PERSON", "{G}": "GPE", "{O}": "ORG"}.get(part)
        word = {"PERSON": lambda: r.choice(SUR) + r.choice(GIV) * r.randint(1, 2), "GPE": lambda: r.choice(CITY),
                "ORG": lambda: r.choice(ORG)}[label]() if label else part
        if label:
            ents.append((len(text), len(text) + len(word), label))
        text += word
    doc = nlp.make_doc(text)
    spans = [doc.char_span(s, e, l, alignment_mode="expand") for s, e, l in ents]
    return Example.from_dict(doc, {"entities": [(sp.start_char, sp.end_char, sp.label_) for sp in spacy.util.filter_spans(spans)]})


fix_random_seed(0)
nlp = spacy.util.load_model_from_config(spacy.util.load_config_from_str(CONFIG), auto_fill=True, validate=True)
data = [example(nlp) for _ in range(400)]
opt = nlp.initialize(lambda: data)
for _ in range(20):
    r.shuffle(data)
    nlp.update(data, sgd=opt, drop=0.1)
nlp.to_disk(sys.argv[1])
