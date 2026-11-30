//! Benzersiz sözcük çözümleme hızı: CPU tek çekirdek, CPU tüm çekirdekler, GPU.
//!
//! Sözcükler biçim üreticisiyle sözlük köklerinden türetilir (plan 06, küme E:
//! sentetik paradigma). Üç yolun sonuçlarının birebir aynı olduğu doğrulanır.
//!
//! cargo run --release -p kokten --example gpu_bench -- [hedef_sözcük_sayısı]
use kokten::*;
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let target: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1_000_000);
    let an = Analyzer::global();
    let t0 = Instant::now();
    let noun_seqs: &[&[&str]] = &[
        &["PL"], &["P1SG"], &["P3SG"], &["ACC"], &["DAT"], &["LOC"], &["ABL"], &["GEN"], &["INS"],
        &["PL", "ACC"], &["PL", "DAT"], &["PL", "LOC"], &["PL", "ABL"], &["PL", "GEN"], &["PL", "P1PL", "ABL"],
        &["P1SG", "ACC"], &["P1SG", "DAT"], &["P2SG", "LOC"], &["P3SG", "ACC"], &["P3SG", "LOC"], &["P3SG", "ABL"],
        &["P1PL", "GEN"], &["P2PL", "INS"], &["PL", "P3SG", "DAT"], &["LOC", "REL_KI"], &["LOC", "REL_KI", "PL"],
        &["LOC", "REL_KI", "PL", "ABL"], &["NESS"], &["NESS", "PL"], &["AGENT_CI"], &["AGENT_CI", "PL", "P1PL", "ABL"],
        &["WITH_LI"], &["WITHOUT"], &["WITHOUT", "NESS"], &["LOC", "COP_PAST", "AGR1PL_B"], &["COP_EVID"],
        &["PL", "COP_PAST"], &["P1SG", "COP_PAST"], &["NESS", "P1SG", "ABL"], &["P3SG", "INS"],
    ];
    let verb_seqs: &[&[&str]] = &[
        &["PAST"], &["PAST", "AGR1SG_B"], &["PAST", "AGR1PL_B"], &["PAST", "AGR3PL"], &["EVID"], &["EVID", "AGR3PL"],
        &["PROG"], &["PROG", "AGR1SG_A"], &["PROG", "COP_PAST"], &["PROG", "COP_PAST", "AGR1PL_B"], &["FUT"],
        &["FUT", "AGR1SG_A"], &["AOR"], &["AOR", "AGR2PL_A"], &["NEG", "AOR_NEG"], &["NEG", "PAST"], &["NEG", "PROG"],
        &["NEG", "FUT", "AGR1PL_A"], &["NEC"], &["COND"], &["COND", "AGR2SG_B"], &["ABLE", "AOR"], &["ABLE", "FUT"],
        &["INABIL", "NEG", "PAST"], &["PASS", "PAST"], &["CAUS", "PAST"], &["CAUS", "PASS", "PAST", "AGR1PL_B"],
        &["NMLZ_DIK", "P1SG", "ACC"], &["NMLZ_DIK", "P3SG", "LOC"], &["NMLZ_DIK", "P2SG", "LOC"], &["PT_FUT", "P1SG"],
        &["PT_AN"], &["PT_AN", "PL"], &["INF_MAK"], &["INF_MAK", "ABL"], &["VN_MA", "P3SG", "ACC"], &["CV_IP"],
        &["CV_ARAK"], &["CV_INCA"], &["CV_MADAN"], &["IMP2PL"], &["IMP3SG"], &["RECIP", "PAST"], &["NEG", "ABLE", "AOR"],
    ];
    let mut lemmas: Vec<(String, bool)> = Vec::new();
    let mut seen = rustc_hash::FxHashSet::default();
    for e in &an.lex.entries {
        let verb = e.pos == lexicon::Pos::Verb;
        if !(verb || e.pos == lexicon::Pos::Noun || e.pos == lexicon::Pos::Adj) {
            continue;
        }
        let l = alphabet::turkish_lowercase(&e.lemma);
        if seen.insert((l.clone(), verb)) {
            lemmas.push((l, verb));
        }
    }
    let words: Vec<String> = lemmas
        .par_iter()
        .flat_map_iter(|(l, verb)| {
            let seqs = if *verb { verb_seqs } else { noun_seqs };
            let mut out = Vec::new();
            for s in seqs {
                out.extend(an.generate(l, s));
            }
            out
        })
        .collect();
    let mut words = words;
    words.par_sort_unstable();
    words.dedup();
    words.truncate(target);
    println!("üretilen benzersiz sözcük: {} ({:.1} sn)", words.len(), t0.elapsed().as_secs_f64());

    let folded: Vec<alphabet::Folded> = words.iter().filter_map(|w| alphabet::fold(w)).collect();
    let codes: Vec<&[u8]> = folded.iter().map(|f| &f.codes[..]).collect();
    let caps: Vec<u8> = folded.iter().map(Analyzer::caps_of).collect();
    let n = codes.len();

    let t = Instant::now();
    let single: Vec<_> = codes.iter().zip(&caps).take(200_000).map(|(c, &cp)| search::best(&an.tables, c, cp)).collect();
    let el1 = t.elapsed().as_secs_f64();
    let rate1 = single.len() as f64 / el1;
    println!("CPU tek çekirdek: {:.0} sözcük/sn ({:.2} µs/sözcük)", rate1, 1e6 / rate1);

    let t = Instant::now();
    let multi: Vec<_> = codes.par_iter().zip(caps.par_iter()).map(|(c, &cp)| search::best(&an.tables, c, cp)).collect();
    let elm = t.elapsed().as_secs_f64();
    println!("CPU {} çekirdek: {:.2} M sözcük/sn ({:.0} ms)", rayon::current_num_threads(), n as f64 / elm / 1e6, elm * 1e3);

    #[cfg(feature = "gpu")]
    {
        if !gpu::Gpu::available() {
            println!("GPU yok");
            return;
        }
        let g = gpu::Gpu::new(&an.tables).unwrap();
        println!("GPU: {}", g.info());
        let _ = g.best_batch(&codes[..n.min(10_000)], &caps[..n.min(10_000)]).unwrap(); // ısınma
        let t = Instant::now();
        let gr = g.best_batch(&codes, &caps).unwrap();
        let elg = t.elapsed().as_secs_f64();
        println!("GPU (aktarım dahil): {:.2} M sözcük/sn ({:.0} ms)", n as f64 / elg / 1e6, elg * 1e3);
        let diff = gr.iter().zip(&multi).filter(|(a, b)| a != b).count();
        let found = gr.iter().filter(|x| x.is_some()).count();
        println!("CPU/GPU farkı: {diff} / {n};  sözlükle çözülen: {:.2}%", 100.0 * found as f64 / n as f64);
        println!("hızlanma: tek çekirdeğe göre ×{:.0}, tüm çekirdeklere göre ×{:.1}", (n as f64 / elg) / rate1, elm / elg);
        assert_eq!(diff, 0);
    }
    let _ = single;
}
