# Trains a small th pipeline with spaCy's newmm tokenizer for the th parity row: uv run python tests/th_pipeline.py OUT
import random
import sys

import spacy
from spacy.training import Example
from spacy.util import fix_random_seed

CONFIG = """
[nlp]
lang = "th"
pipeline = ["ner"]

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
SUR, GIV = ["สมชาย", "สมหญิง", "วิชัย", "กมลา", "ประเสริฐ", "อรุณี"], [" ใจดี", " ศรีสุข", " รักไทย", " วงศ์ใหญ่", ""]
CITY = ["กรุงเทพฯ", "เชียงใหม่", "ภูเก็ต", "ขอนแก่น", "หาดใหญ่", "พัทยา"]
ORG = ["ธนาคารกรุงเทพ", "จุฬาลงกรณ์มหาวิทยาลัย", "การบินไทย", "ปตท.", "กระทรวงการคลัง"]
TMPL = ["คุณ{P}ทำงานที่{G}", "{P}เข้าร่วม{O}เมื่อปีที่แล้ว", "{O}มีสำนักงานใหญ่ที่{G}", "{P}และ{P}ไป{G}เมื่อวาน",
        "ผู้สื่อข่าวรายงานจาก{O}ว่า {P}จะเดินทางไป{G}", "เบอร์โทรของ{P}คือ 081-234-5678"]

def example(nlp):
    text, ents = "", []
    for part in r.choice(TMPL).replace("{", "|{").replace("}", "}|").split("|"):
        label = {"{P}": "PERSON", "{G}": "GPE", "{O}": "ORG"}.get(part)
        word = {"PERSON": lambda: r.choice(SUR) + r.choice(GIV), "GPE": lambda: r.choice(CITY),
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
