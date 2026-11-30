//! Kıyaslama derlemi üretir: plan düzyazısı + üretici ile çekimlenmiş
//! sözlük sözcüklerinden kurulan cümleler (çok sayıda benzersiz sözcük).
//!
//! cargo run --release -p kokten --example make_corpus -- <çıktı.txt> [MB]
use kokten::*;
use rayon::prelude::*;

fn main() {
    let out = std::env::args().nth(1).expect("çıktı yolu");
    let mb: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(16);
    let an = Analyzer::global();
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../plan");
    let mut prose = String::new();
    for e in std::fs::read_dir(&root).unwrap() {
        let p = e.unwrap().path();
        if p.extension().map(|x| x == "txt").unwrap_or(false) {
            prose.push_str(&std::fs::read_to_string(&p).unwrap());
        }
    }
    let seqs: &[&[&str]] = &[&["PL"], &["P3SG", "LOC"], &["PL", "P1PL", "ABL"], &["ACC"], &["NESS", "PL"], &["AGENT_CI", "PL"], &["LOC", "REL_KI"]];
    let vseqs: &[&[&str]] = &[&["PAST", "AGR1PL_B"], &["PROG", "AGR3PL"], &["FUT"], &["NEG", "PROG"], &["NMLZ_DIK", "P3SG", "LOC"], &["CV_IP"]];
    let lemmas: Vec<(String, bool)> = an
        .lex
        .entries
        .iter()
        .filter(|e| matches!(e.pos, lexicon::Pos::Noun | lexicon::Pos::Verb | lexicon::Pos::Adj))
        .map(|e| (alphabet::turkish_lowercase(&e.lemma), e.pos == lexicon::Pos::Verb))
        .collect();
    let forms: Vec<String> = lemmas
        .par_iter()
        .flat_map_iter(|(l, v)| {
            let s = if *v { vseqs } else { seqs };
            s.iter().flat_map(|q| an.generate(l, q)).collect::<Vec<_>>()
        })
        .collect();
    let mut text = String::with_capacity(mb << 20);
    let mut x: u64 = 0x9E3779B97F4A7C15;
    let mut k = 0usize;
    while text.len() < (mb << 20) {
        if k % 3 == 0 {
            // düzyazıdan bir dilim
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let s = (x >> 33) as usize % prose.len().saturating_sub(2000).max(1);
            let s = (0..=s).rev().find(|&i| prose.is_char_boundary(i)).unwrap();
            let e = ((s + 1500).min(prose.len())..=prose.len()).find(|&i| prose.is_char_boundary(i)).unwrap();
            text.push_str(&prose[s..e]);
            text.push('\n');
        } else {
            for j in 0..14 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let w = &forms[(x >> 33) as usize % forms.len()];
                if j == 0 {
                    text.push_str(&alphabet::turkish_capitalize(w));
                } else {
                    text.push(' ');
                    text.push_str(w);
                }
            }
            text.push_str(".\n");
        }
        k += 1;
    }
    std::fs::write(&out, &text).unwrap();
    eprintln!("{} → {:.1} MB, {} üretilmiş biçim havuzu", out, text.len() as f64 / 1e6, forms.len());
}
