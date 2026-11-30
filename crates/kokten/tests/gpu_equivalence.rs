//! GPU çekirdeği ile CPU aramasının birebir eşitliği.
#![cfg(feature = "gpu")]
use kokten::{alphabet, gpu::Gpu, search, Analyzer, Tokenizer};

fn words() -> Vec<String> {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../plan");
    let mut text = String::new();
    for e in std::fs::read_dir(&root).unwrap() {
        let p = e.unwrap().path();
        if p.extension().map(|x| x == "txt").unwrap_or(false) {
            text.push_str(&std::fs::read_to_string(&p).unwrap());
        }
    }
    for f in ["veri/ad_paradigmalari.txt", "veri/fiil_paradigmalari.txt", "veri/baglamli_cozumler.txt", "veri/kok_ve_taban_dizini.txt"] {
        text.push_str(&std::fs::read_to_string(root.join(f)).unwrap());
    }
    let segs = kokten::pretok::segment(&text);
    let mut w: Vec<String> = segs
        .iter()
        .filter(|s| s.kind == kokten::pretok::SegKind::Word)
        .map(|s| s.text(&text).to_string())
        .collect();
    w.sort();
    w.dedup();
    w
}

#[test]
fn gpu_matches_cpu() {
    if !Gpu::available() {
        eprintln!("CUDA aygıtı yok; sınama atlandı");
        return;
    }
    let an = Analyzer::global();
    let gpu = Gpu::new(&an.tables).expect("GPU açılamadı");
    eprintln!("{}", gpu.info());
    let ws = words();
    let folded: Vec<_> = ws.iter().filter_map(|w| alphabet::fold(w)).collect();
    let codes: Vec<&[u8]> = folded.iter().map(|f| &f.codes[..]).collect();
    let caps: Vec<u8> = folded.iter().map(Analyzer::caps_of).collect();
    let t = std::time::Instant::now();
    let g = gpu.best_batch(&codes, &caps).unwrap();
    eprintln!("{} sözcük GPU'da {:?}", codes.len(), t.elapsed());
    let t = std::time::Instant::now();
    let c: Vec<_> = folded.iter().zip(&caps).map(|(f, &cp)| search::best(&an.tables, &f.codes, cp)).collect();
    eprintln!("aynı sözcükler tek çekirdek CPU'da {:?}", t.elapsed());
    let mut diff = 0;
    for i in 0..folded.len() {
        if c[i] != g[i] {
            diff += 1;
            if diff < 10 {
                eprintln!("FARK {}: cpu={:?} gpu={:?}", alphabet::to_string(&folded[i].codes), c[i], g[i]);
            }
        }
    }
    assert_eq!(diff, 0, "{diff} sözcükte CPU/GPU farkı");

    // uçtan uca: GPU ön-çözümlemeli kodlama = CPU kodlaması
    let tok = Tokenizer::new();
    let texts: Vec<&str> = vec!["Gözlükçülerimizden biri geldi.", "Kitabı rafa koydum, Ela’nın kitabı rafta kaldı.", "lunatekten 3'te çıkmıyor"];
    let cpu: Vec<_> = texts.iter().map(|t| tok.encode(t)).collect();
    let tok2 = Tokenizer::new();
    let gpu_enc = tok2.encode_batch_gpu(&gpu, &texts).unwrap();
    assert_eq!(cpu, gpu_enc);
}
