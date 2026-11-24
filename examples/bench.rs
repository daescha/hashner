use std::time::Instant;

use hashner::model::Model;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

// Times inference over the reference texts: cargo run --release --example bench MODEL REFERENCE
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t0 = Instant::now();
    let m = Model::load(&a[1]).unwrap();
    println!("load {:?}", t0.elapsed());
    let docs: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(&a[2]).unwrap()).unwrap();
    let src: Vec<char> = docs
        .iter()
        .flat_map(|d| format!("{} ", d["text"].as_str().unwrap()).chars().collect::<Vec<_>>())
        .collect();
    for size in [200, 1000, 4000] {
        let texts: Vec<String> = (0..src.len().saturating_sub(size))
            .step_by(size)
            .take(50)
            .map(|o| src[o..o + size].iter().collect())
            .collect();
        let reps = (20000 / size).max(1);
        let n = (reps * texts.len()) as f64;
        let t0 = Instant::now();
        for _ in 0..reps {
            for t in &texts {
                let toks = m.tokenizer.tokenize(t);
                std::hint::black_box(m.ner(&toks.iter().map(|t| t.text).collect::<Vec<_>>()));
            }
        }
        let el = t0.elapsed().as_secs_f64() * 1000.0 / n;
        let t0 = Instant::now();
        for _ in 0..reps {
            for t in &texts {
                std::hint::black_box(m.tokenizer.tokenize(t));
            }
        }
        let tok = t0.elapsed().as_secs_f64() * 1000.0 / n;
        println!("chars={size} texts={} ms/text={el:.3} tokenizer_ms/text={tok:.3}", texts.len());
    }
    let st = std::fs::read_to_string("/proc/self/status").unwrap();
    println!(
        "{}",
        st.lines()
            .filter(|l| l.starts_with("VmRSS") || l.starts_with("VmHWM"))
            .collect::<Vec<_>>()
            .join(" ")
    );
}
