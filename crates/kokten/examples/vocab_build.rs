//! Varsayılan sözlüğü üretir: cargo run --release --example vocab_build -- <çıktı.json>
use kokten::*;
fn main() {
    let out = std::env::args().nth(1).unwrap_or_else(|| "crates/kokten/data/vocab/kokten-tr.json".into());
    let t0 = std::time::Instant::now();
    let v = Vocab::build_from_lexicon(Analyzer::global(), 8000);
    v.save(std::path::Path::new(&out)).unwrap();
    eprintln!("{} → {} ({:?})", v.stats(), out, t0.elapsed());
}
