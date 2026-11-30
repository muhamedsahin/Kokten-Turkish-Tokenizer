//! Plan 06 "iç sınır P/R/F1" değerlendirmesi.
//!
//! Altın bölümlemeler plan/veri tablolarından alınır (kör sınav DEĞİLDİR; plan
//! bunları geliştirme ve yönerge verisi olarak tanımlar):
//!   baglamli_cozumler (yuzey_parcalari), ek_envanteri (ornek_parcalari),
//!   ek_yuzeyleri (taban_ornegi + ek), gecis_ve_karsi_ornekler (olumlu_tanik).
//!
//! Karşılaştırma: aynı söz varlığı + plan düzyazısı üzerinde eğitilmiş saf
//! BPE (sınır bilgisi olmadan, 8k / 32k birleştirme).
//!
//! cargo run --release -p kokten --example boundary_eval
use kokten::*;
use rustc_hash::{FxHashMap, FxHashSet};

fn plan(name: &str) -> String {
    std::fs::read_to_string(std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../plan").join(name)).unwrap()
}

/// "kitab+ı" → ("kitabı", {5})  (kod noktası sınırları)
fn gold_of(seg: &str) -> (String, Vec<usize>) {
    let parts: Vec<&str> = seg.split('+').filter(|p| !p.is_empty()).collect();
    let mut w = String::new();
    let mut b = Vec::new();
    for (i, p) in parts.iter().enumerate() {
        w.push_str(p);
        if i + 1 < parts.len() {
            b.push(w.chars().count());
        }
    }
    (w, b)
}

#[derive(Default)]
struct Score {
    tp: usize,
    fp: usize,
    fn_: usize,
    exact: usize,
    n: usize,
}
impl Score {
    fn add(&mut self, pred: &[usize], gold: &[usize]) {
        let p: FxHashSet<usize> = pred.iter().copied().collect();
        let g: FxHashSet<usize> = gold.iter().copied().collect();
        let tp = p.intersection(&g).count();
        self.tp += tp;
        self.fp += p.len() - tp;
        self.fn_ += g.len() - tp;
        self.n += 1;
        if p == g {
            self.exact += 1;
        }
    }
    fn row(&self, name: &str) -> String {
        let p = self.tp as f64 / (self.tp + self.fp).max(1) as f64;
        let r = self.tp as f64 / (self.tp + self.fn_).max(1) as f64;
        let f = 2.0 * self.tp as f64 / (2 * self.tp + self.fp + self.fn_).max(1) as f64;
        format!("| {name:<34} | {p:>6.3} | {r:>6.3} | {f:>6.3} | {:>6.1}% |", 100.0 * self.exact as f64 / self.n.max(1) as f64)
    }
}

fn main() {
    // ---- altın küme ----
    let mut gold: Vec<(String, Vec<usize>, Option<String>)> = Vec::new(); // (sözcük, sınırlar, cümle)
    for l in plan("veri/baglamli_cozumler.txt").lines().skip(1) {
        let c: Vec<&str> = l.split('\t').collect();
        let (w, b) = gold_of(c[5]);
        gold.push((w, b, Some(c[1].to_string())));
    }
    for l in plan("veri/ek_envanteri.txt").lines().skip(1) {
        let c: Vec<&str> = l.split('\t').collect();
        let (w, b) = gold_of(c[6]);
        if w == c[5] {
            gold.push((w, b, None));
        }
    }
    for l in plan("veri/ek_yuzeyleri.txt").lines().skip(1) {
        let c: Vec<&str> = l.split('\t').collect();
        if c[2] == "—" {
            continue;
        }
        let w = c[3].to_string();
        // taban örneği çekimli bir gövdeyse (kapısı, evleri) yalnız kısmi altındır: atla
        let base_is_root = Analyzer::global().best(c[2]).morphs.is_empty();
        if !base_is_root {
            continue;
        }
        if let Some(rest) = w.strip_prefix(c[2]) {
            let _ = rest;
            gold.push((w.clone(), vec![c[2].chars().count()], None));
        }
    }
    for l in plan("veri/gecis_ve_karsi_ornekler.txt").lines().skip(1) {
        let c: Vec<&str> = l.split('\t').collect();
        let t = c[4];
        if t.contains(' ') {
            continue;
        }
        let (w, b) = gold_of(t);
        gold.push((w, b, None));
    }
    // aynı sözcük + aynı sınırlar tekrarını at
    let mut seen = FxHashSet::default();
    gold.retain(|(w, b, s)| seen.insert((w.clone(), b.clone(), s.clone())));
    println!("altın küme: {} hedef sözcük (geliştirme verisi, kör değil)\n", gold.len());

    let an = Analyzer::global();
    let bounds_cp = |word: &str, a: &Analysis| -> Vec<usize> {
        let _ = word;
        a.boundaries_cp()
    };

    // ---- Kökten bağlamsız ----
    let mut k_stable = Score::default();
    for (w, g, _) in &gold {
        let a = an.best(w);
        k_stable.add(&bounds_cp(w, &a), g);
    }
    // ---- Kökten belge bağlamı (cümlesi olanlar bağlamla) ----
    let mut k_doc = Score::default();
    for (w, g, s) in &gold {
        let a = match s {
            Some(sent) => {
                let ua = an.analyze_text(sent, Profile::Document);
                ua.iter().find(|u| u.text == *w).and_then(|u| u.best().cloned()).unwrap_or_else(|| an.best(w))
            }
            None => an.best(w),
        };
        if std::env::var("KOKTEN_SHOW").is_ok() && a.boundaries_cp() != *g {
            let mut gs = String::new();
            for (i, ch) in w.chars().enumerate() {
                if g.contains(&i) { gs.push('+'); }
                gs.push(ch);
            }
            eprintln!("  HATA {w}: altın {gs}  bulunan {} [{}]", a.segmentation(), a.morph_string());
        }
        k_doc.add(&a.boundaries_cp(), g);
    }

    // ---- saf BPE taban çizgisi ----
    let mut freq: FxHashMap<String, i64> = FxHashMap::default();
    for e in &an.lex.entries {
        *freq.entry(alphabet::turkish_lowercase(&e.lemma)).or_default() += 1;
    }
    for f in ["00_baslangic.txt", "01_kaynaklar_ve_okuma_rehberi.txt", "02_kok_govde_ve_ek_dilbilgisi.txt", "03_ses_uyumu_ve_yuzey_hizalama.txt", "04_tokenizer_tasarimi_ve_ornek_cikti.txt", "05_veri_uretimi_ve_etiketleme.txt", "06_basari_olcumu_ve_deneyler.txt", "07_yol_haritasi_ve_yayin_kararlari.txt", "08_veri_sozlugu.txt"] {
        let t = plan(f);
        for s in pretok::segment(&t) {
            if s.kind == pretok::SegKind::Word {
                *freq.entry(alphabet::turkish_lowercase(s.text(&t))).or_default() += 1;
            }
        }
    }
    // altın sözcükleri eğitimden çıkar (sızıntı olmasın)
    for (w, _, _) in &gold {
        freq.remove(&alphabet::turkish_lowercase(w));
    }
    let mut rows = vec![k_stable.row("Kökten (bağlamsız, kararlı)"), k_doc.row("Kökten (belge bağlamı)")];
    for merges in [8000usize, 32000] {
        // karakter sembolleri
        let mut sym_of: FxHashMap<String, u32> = FxHashMap::default();
        let mut strs: Vec<String> = Vec::new();
        let mut words: Vec<(Vec<u32>, i64)> = Vec::new();
        let intern = |s: String, sym_of: &mut FxHashMap<String, u32>, strs: &mut Vec<String>| -> u32 {
            if let Some(&i) = sym_of.get(&s) {
                return i;
            }
            let i = strs.len() as u32;
            strs.push(s.clone());
            sym_of.insert(s, i);
            i
        };
        for (w, c) in &freq {
            let syms: Vec<u32> = w.chars().map(|ch| intern(ch.to_string(), &mut sym_of, &mut strs)).collect();
            words.push((syms, *c));
        }
        words.sort();
        let mut strs2 = strs.clone();
        let mut sym2 = sym_of.clone();
        let rules = bpe::train(&mut words, merges, 2, |a, b| {
            let s = format!("{}{}", strs2[a as usize], strs2[b as usize]);
            if let Some(&i) = sym2.get(&s) {
                return i;
            }
            let i = strs2.len() as u32;
            strs2.push(s.clone());
            sym2.insert(s, i);
            i
        });
        let m = bpe::Merges::new(rules);
        let mut sc = Score::default();
        for (w, g, _) in &gold {
            let lw = alphabet::turkish_lowercase(w);
            let mut syms: Vec<u32> = lw.chars().map(|ch| *sym2.get(&ch.to_string()).unwrap_or(&0)).collect();
            m.apply(&mut syms);
            let mut b = Vec::new();
            let mut cp = 0;
            for s in &syms[..syms.len().saturating_sub(1)] {
                cp += strs2[*s as usize].chars().count();
                b.push(cp);
            }
            sc.add(&b, g);
        }
        rows.push(sc.row(&format!("Saf BPE ({}k birleştirme)", merges / 1000)));
    }
    // her karakter ayrı (üst sınır geri çağırma)
    let mut chars = Score::default();
    for (w, g, _) in &gold {
        let n = w.chars().count();
        chars.add(&(1..n).collect::<Vec<_>>(), g);
    }
    rows.push(chars.row("Karakter düzeyi"));
    println!("| Yöntem                             |   P    |   R    |   F1   | tam eş. |");
    println!("|------------------------------------|--------|--------|--------|---------|");
    for r in rows {
        println!("{r}");
    }
}
