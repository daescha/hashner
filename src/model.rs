use rustc_hash::FxHashMap;
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

// State features of the greedy NER transition system: the next token, the entity start and the last entity token.
const NF: usize = 3;

use std::path::Path;

use crate::Error;

// A memory-mapped little-endian .npy array and the byte offset of its data.
struct Npy(memmap2::Mmap, usize);

impl Npy {
    fn open<T: bytemuck::Pod>(dir: &Path, name: &str, descr: &str) -> Result<Npy, Error> {
        let path = dir.join(format!("{name}.npy"));
        let p = path.display();
        let f = std::fs::File::open(&path).map_err(|e| format!("{p}: {e}"))?;
        // SAFETY: the map is read-only and model files must not change while loaded.
        let m = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| format!("{p}: {e}"))?;
        let off = match m.get(..12) {
            Some([0x93, b'N', b'U', b'M', b'P', b'Y', 1, _, a, b, ..]) => 10 + u16::from_le_bytes([*a, *b]) as usize,
            Some([0x93, b'N', b'U', b'M', b'P', b'Y', _, _, a, b, c, d]) => 12 + u32::from_le_bytes([*a, *b, *c, *d]) as usize,
            _ => return Err(format!("{p}: not a .npy file").into()),
        };
        let ok = m
            .get(..off)
            .is_some_and(|h| String::from_utf8_lossy(h).contains(&format!("'descr': '{descr}'")));
        if !ok || bytemuck::try_cast_slice::<u8, T>(&m[off..]).is_err() {
            return Err(format!("{p}: expected a {descr} array").into());
        }
        Ok(Npy(m, off))
    }

    fn get<T: bytemuck::Pod>(&self) -> &[T] {
        bytemuck::cast_slice(&self.0[self.1..])
    }
}

#[derive(serde::Deserialize, Clone, Copy)]
#[serde(rename_all = "UPPERCASE")]
enum Attr {
    Norm,
    Prefix,
    Suffix,
    Shape,
}

#[derive(serde::Deserialize)]
struct Index {
    #[serde(default = "one")]
    format: u32,
    arrays: FxHashMap<String, Vec<usize>>,
    attrs: Option<Vec<Attr>>,
    seeds: Vec<u32>,
    moves: Vec<String>,
    lex_norm_hashed: FxHashMap<String, String>,
    base_norms: FxHashMap<String, String>,
    special_norms: FxHashMap<String, String>,
    symbols: FxHashMap<String, u64>,
    #[serde(default)]
    floret: Option<Floret>,
}

// spaCy's floret vectors: a word's vector is the mean of the rows its padded char n-grams hash to.
#[derive(serde::Deserialize)]
struct Floret {
    minn: usize,
    maxn: usize,
    hash_count: usize,
    hash_seed: u32,
    bow: String,
    eow: String,
}

impl Floret {
    fn vector(&self, word: &str, table: &[f32], out: &mut [f32]) {
        let key: Vec<char> = self.bow.chars().chain(word.chars()).chain(self.eow.chars()).collect();
        let w = out.len();
        let nr = table.len() / w;
        let mut rows = vec![];
        let grams = (self.minn..=self.maxn).flat_map(|n| (0..(key.len() + 1).saturating_sub(n)).map(move |s| (s, s + n)));
        for (a, b) in std::iter::once((0, key.len())).chain(grams) {
            let g: String = key[a..b].iter().collect();
            rows.extend(
                murmur3(g.as_bytes(), self.hash_seed)[..self.hash_count.min(4)]
                    .iter()
                    .map(|&h| h as usize % nr),
            );
        }
        let scale = (1.0 / rows.len() as f64) as f32;
        for r in rows {
            for (o, x) in out.iter_mut().zip(&table[r * w..(r + 1) * w]) {
                *o += x * scale;
            }
        }
    }
}

fn one() -> u32 {
    1
}

/// A spaCy NER model loaded from an export.py directory, with its tokenizer.
pub struct Model {
    pub tokenizer: crate::Tokenizer,
    embeds: Vec<(Npy, u32, Attr)>,
    // Static vector projection, vector table, sorted keys and their rows.
    vectors: Option<[Npy; 4]>,
    // Maxout weights and bias, then LayerNorm gain and bias; the first layer reduces the embeddings.
    layers: Vec<[Npy; 4]>,
    proj_w: Npy,
    proj_b: Npy,
    lower_w: Npy,
    lower_b: Npy,
    lower_pad: Npy,
    upper_w: Npy,
    upper_b: Npy,
    lex_norm: FxHashMap<u64, String>,
    base_norms: FxHashMap<String, String>,
    special: FxHashMap<String, String>,
    symbols: FxHashMap<String, u64>,
    floret: Option<Floret>,
    moves: Vec<(u8, String)>,
    // Token width, maxout pieces, encoder window, vector width, hidden width, state width and state pieces.
    dims: [usize; 7],
}

// Y[t][o] = W[o]·X[t]; W is no x ni, X is n x ni, Y is n x no, all row-major.
fn matmul(w: &[f32], x: &[f32], n: usize, ni: usize, no: usize, y: &mut [f32]) {
    assert!(x.len() >= n * ni && y.len() >= n * no && w.len() >= no * ni);
    unsafe {
        gemm::gemm(
            n,
            no,
            ni,
            y.as_mut_ptr(),
            1,
            no as isize,
            false,
            x.as_ptr(),
            1,
            ni as isize,
            w.as_ptr(),
            ni as isize,
            1,
            0.0,
            1.0,
            false,
            false,
            false,
            gemm::Parallelism::None,
        );
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut acc = [0f32; 8];
    for (ca, cb) in ca.iter().zip(cb) {
        for j in 0..8 {
            acc[j] += ca[j] * cb[j];
        }
    }
    acc.iter().sum::<f32>() + ra.iter().zip(rb).map(|(x, y)| x * y).sum::<f32>()
}

// Writes the maximum over P pieces of z + b to y and returns the sum of y.
fn maxout<const P: usize>(z: &[f32], b: &[f32], y: &mut [f32]) -> f32 {
    let mut sum = 0f32;
    for ((y, z), b) in y.iter_mut().zip(z.as_chunks::<P>().0).zip(b.as_chunks::<P>().0) {
        *y = (1..P).fold(z[0] + b[0], |m, k| m.max(z[k] + b[k]));
        sum += *y;
    }
    sum
}

// MurmurHash3_x64_128, split into four little-endian u32 words as thinc's HashEmbed and floret use them.
fn murmur3(data: &[u8], seed: u32) -> [u32; 4] {
    const C1: u64 = 0x87c37b91114253d5;
    const C2: u64 = 0x4cf5ad432745937f;
    let fmix = |mut h: u64| {
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
        h ^ h >> 33
    };
    let (mut h1, mut h2) = (seed as u64, seed as u64);
    let (blocks, tail) = data.as_chunks::<16>();
    for b in blocks {
        let k1 = u64::from_le_bytes(b[..8].try_into().unwrap());
        let k2 = u64::from_le_bytes(b[8..].try_into().unwrap());
        h1 ^= k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        h1 = h1.rotate_left(27).wrapping_add(h2).wrapping_mul(5).wrapping_add(0x52dce729);
        h2 ^= k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        h2 = h2.rotate_left(31).wrapping_add(h1).wrapping_mul(5).wrapping_add(0x38495ab5);
    }
    let le = |b: &[u8]| b.iter().rev().fold(0u64, |a, &x| a << 8 | x as u64);
    if tail.len() > 8 {
        h2 ^= le(&tail[8..]).wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
    }
    if !tail.is_empty() {
        h1 ^= le(&tail[..tail.len().min(8)]).wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
    }
    h1 ^= data.len() as u64;
    h2 ^= data.len() as u64;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 = fmix(h1);
    h2 = fmix(h2);
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    [h1 as u32, (h1 >> 32) as u32, h2 as u32, (h2 >> 32) as u32]
}

// Python's str.isdigit also accepts these superscript, subscript and circled digits, which are not in category Nd.
fn is_other_digit(c: char) -> bool {
    matches!(c, '\u{B2}'..='\u{B3}' | '\u{B9}' | '\u{1369}'..='\u{1371}' | '\u{19DA}' | '\u{2070}' | '\u{2074}'..='\u{2079}'
        | '\u{2080}'..='\u{2089}' | '\u{2460}'..='\u{2468}' | '\u{2474}'..='\u{247C}' | '\u{2488}'..='\u{2490}' | '\u{24EA}'
        | '\u{24F5}'..='\u{24FD}' | '\u{24FF}' | '\u{2776}'..='\u{277E}' | '\u{2780}'..='\u{2788}' | '\u{278A}'..='\u{2792}'
        | '\u{10A40}'..='\u{10A43}' | '\u{10E60}'..='\u{10E68}' | '\u{11052}'..='\u{1105A}' | '\u{1F100}'..='\u{1F10A}')
}

fn shape(s: &str) -> String {
    if s.chars().count() >= 100 {
        return "LONG".into();
    }
    let (mut out, mut last, mut seq) = (String::new(), None, 0);
    for c in s.chars() {
        let sc = if c.general_category_group() == GeneralCategoryGroup::Letter {
            if c.general_category() == GeneralCategory::UppercaseLetter {
                'X'
            } else {
                'x'
            }
        } else if c.general_category() == GeneralCategory::DecimalNumber || is_other_digit(c) {
            'd'
        } else {
            c
        };
        if Some(sc) == last {
            seq += 1;
        } else {
            (seq, last) = (0, Some(sc));
        }
        if seq < 4 {
            out.push(sc);
        }
    }
    out
}

fn is_space(s: &str) -> bool {
    !s.is_empty() && s.chars().all(crate::is_space)
}

impl Model {
    /// Loads a model directory that export.py wrote.
    pub fn load(dir: impl AsRef<Path>) -> Result<Model, Error> {
        let dir = dir.as_ref();
        let path = dir.join("index.json");
        let p = path.display();
        let idx: Index =
            serde_json::from_slice(&std::fs::read(&path).map_err(|e| format!("{p}: {e}"))?).map_err(|e| format!("{p}: {e}"))?;
        if idx.format > 3 {
            return Err(format!("{p}: format {} is newer than the supported format 3", idx.format).into());
        }
        let bad = |why: String| -> Error { format!("{}: unsupported model, {why}", dir.display()).into() };
        let shape = |n: &str| idx.arrays.get(n).map(Vec::as_slice).ok_or_else(|| bad(format!("{n} is missing")));
        // Opens an f32 array whose shape must equal `want`, where 0 matches any size.
        let f = |n: &str, want: &[usize]| -> Result<Npy, Error> {
            let s = shape(n)?;
            if s.len() != want.len() || s.iter().zip(want).any(|(a, b)| *b != 0 && a != b) {
                return Err(bad(format!("{n} has shape {s:?}, expected {want:?}")));
            }
            let a = Npy::open::<f32>(dir, n, "<f4")?;
            if a.get::<f32>().len() != s.iter().product::<usize>() {
                return Err(bad(format!("{n}.npy does not match its shape {s:?}")));
            }
            Ok(a)
        };
        let attrs = idx.attrs.unwrap_or(vec![Attr::Norm, Attr::Prefix, Attr::Suffix, Attr::Shape]);
        let &[w, pieces, _] = shape("maxout0_W")? else {
            return Err(bad("maxout0_W is not 3-dimensional".into()));
        };
        if !(1..=4).contains(&pieces) {
            return Err(bad(format!("maxout0_W has {pieces} maxout pieces, supported are 1 to 4")));
        }
        let nl = (0..).take_while(|i| idx.arrays.contains_key(&format!("maxout{i}_W"))).count();
        let window = if nl > 1 {
            shape("maxout1_W")?.get(2).map_or(0, |k| k / w / 2)
        } else {
            0
        };
        let &[_, no, lp, nh] = shape("lower_W")? else {
            return Err(bad("lower_W is not 4-dimensional".into()));
        };
        if attrs.len() != idx.seeds.len() {
            return Err(bad(format!("{} embedding attrs for {} seeds", attrs.len(), idx.seeds.len())));
        }
        let embeds = (0..attrs.len())
            .map(|i| Ok((f(&format!("embed{i}_E"), &[0, w])?, idx.seeds[i], attrs[i])))
            .collect::<Result<Vec<_>, Error>>()?;
        let vectors = match idx.arrays.get("static_W") {
            Some(s) => {
                let static_w = f("static_W", &[w, 0])?;
                let vecs = Npy::open::<f32>(dir, "vectors", "<f4")?;
                let keys = Npy::open::<u64>(dir, "vec_keys", "<u8")?;
                let rows = Npy::open::<i32>(dir, "vec_rows", "<i4")?;
                let nr = vecs.get::<f32>().len() / s[1].max(1);
                if keys.get::<u64>().len() != rows.get::<i32>().len() || rows.get::<i32>().iter().any(|&r| r < 0 || r as usize >= nr) {
                    return Err(bad("vec_keys and vec_rows do not index vectors.npy".into()));
                }
                Some([static_w, vecs, keys, rows])
            }
            None => None,
        };
        let nv = vectors.as_ref().map_or(0, |v| v[0].get::<f32>().len() / w);
        let layers = (0..nl)
            .map(|i| {
                let ni = if i == 0 {
                    (attrs.len() + nv.min(1)) * w
                } else {
                    (2 * window + 1) * w
                };
                Ok([
                    f(&format!("maxout{i}_W"), &[w, pieces, ni])?,
                    f(&format!("maxout{i}_b"), &[w, pieces])?,
                    f(&format!("ln{i}_G"), &[w])?,
                    f(&format!("ln{i}_b"), &[w])?,
                ])
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let nm = idx.moves.len();
        let moves = idx
            .moves
            .iter()
            .map(|n| match n.split_once('-') {
                Some((a @ ("B" | "I" | "L" | "U"), l)) => Ok((a.as_bytes()[0], l.to_string())),
                None if n == "O" => Ok((b'O', String::new())),
                _ => Err(bad(format!("unknown move {n:?}"))),
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Model {
            tokenizer: crate::Tokenizer::load(dir.join("tokenizer.json"))?,
            embeds,
            vectors,
            layers,
            proj_w: f("proj_W", &[nh, w])?,
            proj_b: f("proj_b", &[nh])?,
            lower_w: f("lower_W", &[NF, no, lp, nh])?,
            lower_b: f("lower_b", &[no, lp])?,
            lower_pad: f("lower_pad", &[1, NF, no, lp])?,
            upper_w: f("upper_W", &[nm, no])?,
            upper_b: f("upper_b", &[nm])?,
            lex_norm: idx.lex_norm_hashed.into_iter().map(|(k, v)| (k.parse().unwrap(), v)).collect(),
            base_norms: idx.base_norms,
            special: idx.special_norms,
            symbols: idx.symbols,
            floret: idx.floret,
            moves,
            dims: [w, pieces, window, nv, nh, no, lp],
        })
    }

    // MurmurHash64A seed 1 as spaCy's StringStore, with symbol names mapped to their IDs.
    fn hash(&self, s: &str) -> u64 {
        if s.is_empty() {
            return 0;
        }
        if let Some(&id) = self.symbols.get(s) {
            return id;
        }
        const M: u64 = 0xc6a4a7935bd1e995;
        let mut b = s.as_bytes();
        let mut h = 1u64 ^ (b.len() as u64).wrapping_mul(M);
        while b.len() >= 8 {
            let mut k = u64::from_le_bytes(b[..8].try_into().unwrap()).wrapping_mul(M);
            k ^= k >> 47;
            h = (h ^ k.wrapping_mul(M)).wrapping_mul(M);
            b = &b[8..];
        }
        if !b.is_empty() {
            for (i, &c) in b.iter().enumerate() {
                h ^= (c as u64) << (8 * i);
            }
            h = h.wrapping_mul(M);
        }
        h ^= h >> 47;
        h = h.wrapping_mul(M);
        h ^ h >> 47
    }

    fn norm(&self, s: &str) -> String {
        if let Some(n) = self
            .special
            .get(s)
            .or_else(|| self.lex_norm.get(&self.hash(s)))
            .or_else(|| self.base_norms.get(s))
        {
            return n.clone();
        }
        s.to_lowercase()
    }

    fn maxout_ln(&self, l: usize, x: &[f32], n: usize, ni: usize, y: &mut [f32]) {
        let [w, p, ..] = self.dims;
        let [mw, b, g, bb] = self.layers[l].each_ref().map(|a| a.get::<f32>());
        let mut z = vec![0f32; n * w * p];
        matmul(mw, x, n, ni, w * p, &mut z);
        for (z, y) in z.chunks_exact(w * p).zip(y.chunks_exact_mut(w)) {
            let mu = match p {
                1 => maxout::<1>(z, b, y),
                2 => maxout::<2>(z, b, y),
                3 => maxout::<3>(z, b, y),
                _ => maxout::<4>(z, b, y),
            } / w as f32;
            let vr: f32 = y.iter().map(|v| (v - mu) * (v - mu)).sum();
            let inv = (1.0 / ((vr / w as f32) as f64 + 1e-8).sqrt()) as f32;
            for ((y, g), bb) in y.iter_mut().zip(g).zip(bb) {
                *y = (*y - mu) * inv * g + bb;
            }
        }
    }

    // Returns the lower-layer precomputed features, tokens x NF x state width x state pieces.
    fn encode(&self, toks: &[&str], norms: Option<&[&str]>) -> Vec<f32> {
        let [w, _, ws, nv, nh, no, lp] = self.dims;
        let (nt, nx) = (toks.len(), self.embeds.len() + nv.min(1));
        let (mut x, mut v, mut s) = (vec![0f32; nt * nx * w], vec![0f32; nt * nv], vec![0f32; nt * w]);
        for (t, &tok) in toks.iter().enumerate() {
            let xr = &mut x[t * nx * w..];
            let cs: Vec<char> = tok.chars().collect();
            for (f, (e, seed, attr)) in self.embeds.iter().enumerate() {
                let fs = match attr {
                    Attr::Norm => norms.map_or_else(|| self.norm(tok), |n| n[t].to_string()),
                    Attr::Prefix => cs[..1].iter().collect(),
                    Attr::Suffix => cs[cs.len().saturating_sub(3)..].iter().collect(),
                    Attr::Shape => shape(tok),
                };
                let e = e.get::<f32>();
                let rows = (e.len() / w) as u32;
                for k in murmur3(&self.hash(&fs).to_le_bytes(), *seed) {
                    let row = &e[(k % rows) as usize * w..][..w];
                    for (a, r) in xr[f * w..(f + 1) * w].iter_mut().zip(row) {
                        *a += r;
                    }
                }
            }
            if let Some([_, vecs, keys, rows]) = &self.vectors {
                let out = &mut v[t * nv..(t + 1) * nv];
                if let Some(f) = &self.floret {
                    f.vector(tok, vecs.get(), out);
                } else if let Ok(i) = keys.get::<u64>().binary_search(&self.hash(tok)) {
                    let r = rows.get::<i32>()[i] as usize;
                    out.copy_from_slice(&vecs.get::<f32>()[r * nv..(r + 1) * nv]);
                }
            }
        }
        if let Some([static_w, ..]) = &self.vectors {
            matmul(static_w.get(), &v, nt, nv, w, &mut s);
            for t in 0..nt {
                x[(t + 1) * nx * w - w..(t + 1) * nx * w].copy_from_slice(&s[t * w..(t + 1) * w]);
            }
        }
        let mut embed = vec![0f32; nt * w];
        self.maxout_ln(0, &x, nt, nx * w, &mut embed);
        let pad = ws * (self.layers.len() - 1);
        let (nn, k) = (nt + 2 * pad, 2 * ws + 1);
        let mut h = vec![0f32; nn * w];
        h[pad * w..(pad + nt) * w].copy_from_slice(&embed);
        let (mut win, mut hn) = (vec![0f32; nn * k * w], vec![0f32; nn * w]);
        for l in 1..self.layers.len() {
            for i in 0..nn {
                let wr = &mut win[i * k * w..(i + 1) * k * w];
                for d in 0..k {
                    let dst = &mut wr[d * w..(d + 1) * w];
                    match (i + d).checked_sub(ws).filter(|&j| j < nn) {
                        Some(j) => dst.copy_from_slice(&h[j * w..(j + 1) * w]),
                        None => dst.fill(0.0),
                    }
                }
            }
            self.maxout_ln(l, &win, nn, k * w, &mut hn);
            for (a, b) in h.iter_mut().zip(&hn) {
                *a += b;
            }
        }
        let enc = &h[pad * w..(pad + nt) * w];
        let mut proj = vec![0f32; nt * nh];
        matmul(self.proj_w.get(), enc, nt, w, nh, &mut proj);
        for (p, b) in proj.iter_mut().zip(self.proj_b.get::<f32>().iter().cycle()) {
            *p += b;
        }
        let mut pre = vec![0f32; nt * NF * no * lp];
        matmul(self.lower_w.get(), &proj, nt, nh, NF * no * lp, &mut pre);
        pre
    }

    /// Lists the entity labels the model predicts, sorted and without duplicates.
    pub fn labels(&self) -> Vec<&str> {
        let mut l: Vec<&str> = self.moves.iter().map(|(_, l)| l.as_str()).filter(|l| !l.is_empty()).collect();
        l.sort_unstable();
        l.dedup();
        l
    }

    /// Finds the entities in a text.
    pub fn entities(&self, text: &str) -> Vec<crate::Entity> {
        let toks = self.tokenizer.tokenize(text);
        let words: Vec<&str> = toks.iter().map(|t| t.text).collect();
        let norms: Option<Vec<&str>> = toks.iter().map(|t| t.norm.as_deref()).collect();
        self.run(&words, norms.as_deref())
            .into_iter()
            .map(|(s, e, label)| crate::Entity {
                start: toks[s].start,
                end: toks[e - 1].end,
                label,
            })
            .collect()
    }

    /// Finds entities in pre-tokenized text and returns them as token index ranges with their labels.
    pub fn ner(&self, toks: &[&str]) -> Vec<(usize, usize, String)> {
        self.run(toks, None)
    }

    /// Like `ner`, with each token's `NORM` given, as segmenter tokenizers such as Japanese set it.
    pub fn ner_with_norms(&self, toks: &[&str], norms: &[&str]) -> Vec<(usize, usize, String)> {
        assert_eq!(toks.len(), norms.len(), "one norm per token");
        self.run(toks, Some(norms))
    }

    fn run(&self, toks: &[&str], norms: Option<&[&str]>) -> Vec<(usize, usize, String)> {
        if toks.is_empty() {
            return vec![];
        }
        self.decode(toks, &self.encode(toks, norms))
    }

    #[allow(clippy::needless_range_loop)]
    fn decode(&self, toks: &[&str], pre: &[f32]) -> Vec<(usize, usize, String)> {
        let n = toks.len();
        let (mut ents, mut open, mut start, mut label) = (vec![], false, 0, "");
        let [.., no, lp] = self.dims;
        let fo = no * lp;
        let (mut un, mut hv) = (vec![0f32; fo], vec![0f32; no]);
        let (lower_b, lower_pad) = (self.lower_b.get::<f32>(), self.lower_pad.get::<f32>());
        let (upper_w, upper_b) = (self.upper_w.get::<f32>(), self.upper_b.get::<f32>());
        for i in 0..n {
            let ids: [Option<usize>; NF] = if open {
                [Some(i), Some(start), Some(i - 1)]
            } else {
                [Some(i), None, None]
            };
            un.copy_from_slice(lower_b);
            for (f, id) in ids.iter().enumerate() {
                let src = match id {
                    Some(id) => &pre[(id * NF + f) * fo..][..fo],
                    None => &lower_pad[f * fo..][..fo],
                };
                for (u, s) in un.iter_mut().zip(src) {
                    *u += s;
                }
            }
            for (h, u) in hv.iter_mut().zip(un.chunks_exact(lp)) {
                *h = u.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            }
            let mut best: Option<(usize, f32)> = None;
            for (c, (act, ml)) in self.moves.iter().enumerate() {
                let ok = match act {
                    b'B' => !open && n - i >= 2 && !ml.is_empty() && !is_space(toks[i]),
                    b'I' => open && n - i >= 2 && !ml.is_empty() && ml == label,
                    b'L' => open && !ml.is_empty() && ml == label,
                    b'U' => !open && !ml.is_empty() && !is_space(toks[i]),
                    _ => !open,
                };
                if !ok {
                    continue;
                }
                let s = dot(&upper_w[c * no..(c + 1) * no], &hv) + upper_b[c];
                if best.is_none_or(|(_, b)| s > b) {
                    best = Some((c, s));
                }
            }
            let (act, ml) = &self.moves[best.unwrap().0];
            match act {
                b'B' => (open, start, label) = (true, i, ml.as_str()),
                b'L' => {
                    ents.push((start, i + 1, label.to_string()));
                    open = false;
                }
                b'U' => ents.push((i, i + 1, ml.clone())),
                _ => {}
            }
        }
        ents
    }
}
