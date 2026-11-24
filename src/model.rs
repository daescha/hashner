use rustc_hash::FxHashMap;
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

const W: usize = 96;
const H: usize = 64;
const NF: usize = 3;
const PAD: usize = 4;
const FO: usize = H * 2;

type Error = Box<dyn std::error::Error + Send + Sync>;

// A memory-mapped little-endian .npy array and the byte offset of its data.
struct Npy(memmap2::Mmap, usize);

impl Npy {
    fn open<T: bytemuck::Pod>(dir: &str, name: &str, descr: &str) -> Result<Npy, Error> {
        let path = format!("{dir}/{name}.npy");
        let f = std::fs::File::open(&path).map_err(|e| format!("{path}: {e}"))?;
        // SAFETY: the map is read-only and model files must not change while loaded.
        let m = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| format!("{path}: {e}"))?;
        let off = match m.get(..12) {
            Some([0x93, b'N', b'U', b'M', b'P', b'Y', 1, _, a, b, ..]) => 10 + u16::from_le_bytes([*a, *b]) as usize,
            Some([0x93, b'N', b'U', b'M', b'P', b'Y', _, _, a, b, c, d]) => 12 + u32::from_le_bytes([*a, *b, *c, *d]) as usize,
            _ => return Err(format!("{path}: not a .npy file").into()),
        };
        let ok = m
            .get(..off)
            .is_some_and(|h| String::from_utf8_lossy(h).contains(&format!("'descr': '{descr}'")));
        if !ok || bytemuck::try_cast_slice::<u8, T>(&m[off..]).is_err() {
            return Err(format!("{path}: expected a {descr} array").into());
        }
        Ok(Npy(m, off))
    }

    fn get<T: bytemuck::Pod>(&self) -> &[T] {
        bytemuck::cast_slice(&self.0[self.1..])
    }
}

#[derive(serde::Deserialize)]
struct Index {
    seeds: Vec<u32>,
    moves: Vec<String>,
    lex_norm_hashed: FxHashMap<String, String>,
    base_norms: FxHashMap<String, String>,
    special_norms: FxHashMap<String, String>,
    symbols: FxHashMap<String, u64>,
}

pub struct Model {
    pub tokenizer: crate::Tokenizer,
    e: [Npy; 4],
    seeds: [u32; 4],
    // Static vector projection, vector table, sorted keys and their rows.
    vectors: Option<[Npy; 4]>,
    mw: [Npy; 5],
    mb: [Npy; 5],
    ln_g: [Npy; 5],
    ln_b: [Npy; 5],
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
    moves: Vec<(u8, String)>,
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
    let mut acc = [0f32; 8];
    for (ca, cb) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for j in 0..8 {
            acc[j] += ca[j] * cb[j];
        }
    }
    acc.iter().sum()
}

fn murmur3(val: u64, seed: u32) -> [u32; 4] {
    let mut h1 = val
        .wrapping_mul(0x87c37b91114253d5)
        .rotate_left(31)
        .wrapping_mul(0x4cf5ad432745937f);
    h1 ^= seed as u64 ^ 8;
    let mut h2 = seed as u64 ^ 8;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    let fmix = |mut h: u64| {
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
        h ^ h >> 33
    };
    h1 = fmix(h1);
    h2 = fmix(h2);
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    [h1 as u32, (h1 >> 32) as u32, h2 as u32, (h2 >> 32) as u32]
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
        } else if c.general_category() == GeneralCategory::DecimalNumber {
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
    pub fn load(dir: &str) -> Result<Model, Error> {
        let idx: Index = serde_json::from_slice(&std::fs::read(format!("{dir}/index.json"))?)?;
        let f = |n: &str| Npy::open::<f32>(dir, n, "<f4");
        let arr = |p: &str, s: &str| -> Result<[Npy; 5], Error> {
            (0..5)
                .map(|i| f(&format!("{p}{i}{s}")))
                .collect::<Result<Vec<_>, _>>()
                .map(|v| v.try_into().unwrap_or_else(|_| unreachable!()))
        };
        let vectors = if std::path::Path::new(&format!("{dir}/static_W.npy")).exists() {
            Some([
                f("static_W")?,
                f("vectors")?,
                Npy::open::<u64>(dir, "vec_keys", "<u8")?,
                Npy::open::<i32>(dir, "vec_rows", "<i4")?,
            ])
        } else {
            None
        };
        Ok(Model {
            tokenizer: crate::Tokenizer::load(&format!("{dir}/tokenizer.json"))?,
            e: [f("embed0_E")?, f("embed1_E")?, f("embed2_E")?, f("embed3_E")?],
            seeds: idx.seeds.as_slice().try_into()?,
            vectors,
            mw: arr("maxout", "_W")?,
            mb: arr("maxout", "_b")?,
            ln_g: arr("ln", "_G")?,
            ln_b: arr("ln", "_b")?,
            proj_w: f("proj_W")?,
            proj_b: f("proj_b")?,
            lower_w: f("lower_W")?,
            lower_b: f("lower_b")?,
            lower_pad: f("lower_pad")?,
            upper_w: f("upper_W")?,
            upper_b: f("upper_b")?,
            lex_norm: idx.lex_norm_hashed.into_iter().map(|(k, v)| (k.parse().unwrap(), v)).collect(),
            base_norms: idx.base_norms,
            special: idx.special_norms,
            symbols: idx.symbols,
            moves: idx
                .moves
                .iter()
                .map(|n| {
                    if n == "O" {
                        (b'O', String::new())
                    } else {
                        (n.as_bytes()[0], n[2..].to_string())
                    }
                })
                .collect(),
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
        let (b, g, bb) = (self.mb[l].get::<f32>(), self.ln_g[l].get::<f32>(), self.ln_b[l].get::<f32>());
        let mut z = vec![0f32; n * W * 3];
        matmul(self.mw[l].get(), x, n, ni, W * 3, &mut z);
        for (z, y) in z.as_chunks::<{ W * 3 }>().0.iter().zip(y.as_chunks_mut::<W>().0) {
            let mut mu = 0f32;
            for o in 0..W {
                y[o] = (z[o * 3] + b[o * 3])
                    .max(z[o * 3 + 1] + b[o * 3 + 1])
                    .max(z[o * 3 + 2] + b[o * 3 + 2]);
                mu += y[o];
            }
            mu /= W as f32;
            let vr: f32 = y.iter().map(|v| (v - mu) * (v - mu)).sum();
            let inv = (1.0 / ((vr / W as f32) as f64 + 1e-8).sqrt()) as f32;
            for o in 0..W {
                y[o] = (y[o] - mu) * inv * g[o] + bb[o];
            }
        }
    }

    // Returns the lower-layer precomputed features, tokens x NF*FO.
    fn encode(&self, toks: &[&str]) -> Vec<f32> {
        let (nt, nx) = (toks.len(), if self.vectors.is_none() { 4 } else { 5 });
        let e = self.e.each_ref().map(|e| e.get::<f32>());
        let (mut x, mut v, mut s) = (vec![0f32; nt * nx * W], vec![0f32; nt * 300], vec![0f32; nt * W]);
        for (t, &tok) in toks.iter().enumerate() {
            let xr = &mut x[t * nx * W..];
            let cs: Vec<char> = tok.chars().collect();
            let feats = [
                self.norm(tok),
                cs[..1].iter().collect(),
                cs[cs.len().saturating_sub(3)..].iter().collect(),
                shape(tok),
            ];
            for (f, fs) in feats.iter().enumerate() {
                let e = e[f];
                let nv = (e.len() / W) as u32;
                for k in murmur3(self.hash(fs), self.seeds[f]) {
                    let row = &e[(k % nv) as usize * W..][..W];
                    for j in 0..W {
                        xr[f * W + j] += row[j];
                    }
                }
            }
            if let Some([_, vecs, keys, rows]) = &self.vectors
                && let Ok(i) = keys.get::<u64>().binary_search(&self.hash(tok))
            {
                let r = rows.get::<i32>()[i] as usize;
                v[t * 300..(t + 1) * 300].copy_from_slice(&vecs.get::<f32>()[r * 300..(r + 1) * 300]);
            }
        }
        if let Some([static_w, ..]) = &self.vectors {
            matmul(static_w.get(), &v, nt, 300, W, &mut s);
            for t in 0..nt {
                x[t * 5 * W + 4 * W..(t + 1) * 5 * W].copy_from_slice(&s[t * W..(t + 1) * W]);
            }
        }
        let mut embed = vec![0f32; nt * W];
        self.maxout_ln(0, &x, nt, nx * W, &mut embed);
        let nn = nt + 2 * PAD;
        let mut h = vec![0f32; nn * W];
        h[PAD * W..(PAD + nt) * W].copy_from_slice(&embed);
        let (mut win, mut nh) = (vec![0f32; nn * 3 * W], vec![0f32; nn * W]);
        for l in 1..=4 {
            for i in 0..nn {
                let wr = &mut win[i * 3 * W..(i + 1) * 3 * W];
                wr.fill(0.0);
                if i > 0 {
                    wr[..W].copy_from_slice(&h[(i - 1) * W..i * W]);
                }
                wr[W..2 * W].copy_from_slice(&h[i * W..(i + 1) * W]);
                if i + 1 < nn {
                    wr[2 * W..].copy_from_slice(&h[(i + 1) * W..(i + 2) * W]);
                }
            }
            self.maxout_ln(l, &win, nn, 3 * W, &mut nh);
            for (a, b) in h.iter_mut().zip(&nh) {
                *a += b;
            }
        }
        let enc = &h[PAD * W..(PAD + nt) * W];
        let mut proj = vec![0f32; nt * H];
        matmul(self.proj_w.get(), enc, nt, W, H, &mut proj);
        for (p, b) in proj.iter_mut().zip(self.proj_b.get::<f32>().iter().cycle()) {
            *p += b;
        }
        let mut pre = vec![0f32; nt * NF * FO];
        matmul(self.lower_w.get(), &proj, nt, H, NF * FO, &mut pre);
        pre
    }

    // Returns entities as token index spans with their labels.
    pub fn ner(&self, toks: &[&str]) -> Vec<(usize, usize, String)> {
        if toks.is_empty() {
            return vec![];
        }
        self.decode(toks, &self.encode(toks))
    }

    #[allow(clippy::needless_range_loop)]
    fn decode(&self, toks: &[&str], pre: &[f32]) -> Vec<(usize, usize, String)> {
        let n = toks.len();
        let (mut ents, mut open, mut start, mut label) = (vec![], false, 0, "");
        let (mut un, mut hv) = ([0f32; FO], [0f32; H]);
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
                    Some(id) => &pre[(id * NF + f) * FO..][..FO],
                    None => &lower_pad[f * FO..][..FO],
                };
                for j in 0..FO {
                    un[j] += src[j];
                }
            }
            for o in 0..H {
                hv[o] = un[o * 2].max(un[o * 2 + 1]);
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
                let s = dot(&upper_w[c * H..(c + 1) * H], &hv) + upper_b[c];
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
