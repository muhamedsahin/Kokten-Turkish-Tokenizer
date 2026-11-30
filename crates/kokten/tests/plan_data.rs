//! Plan klasöründeki veri tablolarıyla sınama.
use kokten::{Analyzer, Profile};
use std::path::PathBuf;

fn plan(name: &str) -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../plan/veri").join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// Örtük (Ø) işlevleri çıkarır: AOR_NEG yalnız yüzeyi varsa sayılır.
fn expected_morphs(header: &str) -> Vec<String> {
    let mut v: Vec<String> = header.split('+').map(|s| s.to_string()).collect();
    // olumsuz geniş zamanın 1. kişilerde Ø olan biçimi yüzey parçası üretmez
    if v.iter().any(|m| m == "NEG_AOR1SG" || m == "AGR1PL_A") {
        v.retain(|m| m != "AOR_NEG");
    }
    v
}

fn paradigm(file: &str) -> (usize, usize, usize, Vec<String>) {
    let a = Analyzer::global();
    let text = plan(file);
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap().split('\t').collect();
    let (mut total, mut top1, mut found) = (0, 0, 0);
    let mut fails = Vec::new();
    for line in lines {
        let cols: Vec<&str> = line.split('\t').collect();
        let base = cols[0];
        for (j, cell) in cols.iter().enumerate().skip(1) {
            let want = expected_morphs(header[j]);
            let cands = a.analyze(cell);
            total += 1;
            let ok = |an: &kokten::Analysis| {
                kokten::alphabet::turkish_lowercase(&an.root) == base && an.morphs.iter().map(|s| s.to_string()).collect::<Vec<_>>() == want
            };
            if cands.first().map(|c| ok(c)).unwrap_or(false) {
                top1 += 1;
            }
            if cands.iter().any(|c| ok(c)) {
                found += 1;
            } else {
                fails.push(format!(
                    "{cell} ({base} {}) → {}",
                    want.join(","),
                    cands.iter().take(3).map(|c| format!("{}[{}]", c.segmentation(), c.morph_string())).collect::<Vec<_>>().join(" | ")
                ));
            }
        }
    }
    (total, top1, found, fails)
}

#[test]
fn noun_paradigms() {
    let (total, top1, found, fails) = paradigm("ad_paradigmalari.txt");
    println!("ad çizelgesi: {found}/{total} aday listesinde, {top1}/{total} ilk sırada");
    for f in &fails {
        println!("  KAÇAN: {f}");
    }
    assert_eq!(found, total, "tüm ad hücreleri aday listesinde olmalı");
}

#[test]
fn verb_paradigms() {
    let (total, top1, found, fails) = paradigm("fiil_paradigmalari.txt");
    println!("fiil çizelgesi: {found}/{total} aday listesinde, {top1}/{total} ilk sırada");
    for f in &fails {
        println!("  KAÇAN: {f}");
    }
    assert_eq!(found, total, "tüm fiil hücreleri aday listesinde olmalı");
}

fn map_gold_morphs(s: &str) -> Vec<String> {
    if s == "—" {
        return vec![];
    }
    s.split(',').map(|x| x.trim().to_string()).collect()
}

/// Kapalı sınıf köklerin işlev adları (plan şeması).
fn our_morphs(an: &kokten::Analysis) -> Vec<String> {
    let mut v: Vec<String> = an.morphs.iter().map(|s| s.to_string()).collect();
    let r = kokten::alphabet::turkish_lowercase(&an.root);
    match (an.root_pos, r.as_str()) {
        ("soru_parçacığı", _) => v.insert(0, "Q".into()),
        ("bağlaç" | "parçacık", "de" | "da") => v.insert(0, "ADD_DE".into()),
        ("bağlaç" | "parçacık", "ki") => v.insert(0, "CONJ_KI".into()),
        _ => {}
    }
    v
}

#[test]
fn contextual_examples() {
    let a = Analyzer::global();
    let text = plan("baglamli_cozumler.txt");
    let (mut total, mut seg_ok, mut full_ok, mut in_cands, mut stable_ok) = (0, 0, 0, 0, 0);
    let mut report = Vec::new();
    for line in text.lines().skip(1) {
        let c: Vec<&str> = line.split('\t').collect();
        let (id, sent, target, lemma, segs, morphs) = (c[0], c[1], c[2], c[3], c[5], c[6]);
        let gold_m = map_gold_morphs(morphs);
        let ua = a.analyze_text(sent, Profile::Document);
        let u = ua.iter().find(|u| u.text == target).unwrap_or_else(|| panic!("{id}: hedef bulunamadı"));
        let ok = |an: &kokten::Analysis| {
            an.segmentation() == segs
                && our_morphs(an) == gold_m
                && kokten::alphabet::turkish_lowercase(&an.root) == kokten::alphabet::turkish_lowercase(lemma)
        };
        total += 1;
        let b = u.best().unwrap();
        if b.segmentation() == segs {
            seg_ok += 1;
        }
        if ok(b) {
            full_ok += 1;
        } else {
            report.push(format!(
                "{id} {target}: beklenen {segs} [{morphs}] kök {lemma} — bulunan {} [{}] kök {}",
                b.segmentation(),
                our_morphs(b).join(","),
                b.root
            ));
        }
        if u.candidates.iter().any(|x| ok(x)) {
            in_cands += 1;
        }
        let st = a.analyze_text(sent, Profile::Stable);
        let su = st.iter().find(|u| u.text == target).unwrap();
        if ok(su.best().unwrap()) {
            stable_ok += 1;
        }
    }
    println!("bağlamlı örnekler: {total} hedef");
    println!("  yüzey bölümleme doğru (belge profili): {seg_ok}/{total}");
    println!("  tam çözüm doğru (belge profili):       {full_ok}/{total}");
    println!("  tam çözüm doğru (bağlamsız):           {stable_ok}/{total}");
    println!("  doğru çözüm aday listesinde:            {in_cands}/{total}");
    for r in &report {
        println!("  HATA {r}");
    }
    assert!(in_cands as f64 >= 0.95 * total as f64);
    assert!(full_ok as f64 >= 0.85 * total as f64);
}

/// Plan 05/06: üretimden analize dönüş. Her çizelge hücresi için kök + işlevler
/// üretilir; üretilen yüzeyler arasında beklenen yazım bulunmalı ve geri
/// çözümleme aynı kök + işlevleri aday listesinde vermelidir.
#[test]
fn generation_roundtrip() {
    let a = Analyzer::global();
    let (mut total, mut gen_ok, mut back_ok) = (0, 0, 0);
    let mut fails = Vec::new();
    for file in ["ad_paradigmalari.txt", "fiil_paradigmalari.txt"] {
        let text = plan(file);
        let mut lines = text.lines();
        let header: Vec<&str> = lines.next().unwrap().split('\t').collect();
        for line in lines {
            let cols: Vec<&str> = line.split('\t').collect();
            let base = cols[0];
            for (j, cell) in cols.iter().enumerate().skip(1) {
                let want = expected_morphs(header[j]);
                let ms: Vec<&str> = want.iter().map(|s| s.as_str()).collect();
                total += 1;
                let forms = a.generate(base, &ms);
                if forms.iter().any(|f| f == cell) {
                    gen_ok += 1;
                } else {
                    fails.push(format!("{base}+{} → {:?} (beklenen {cell})", ms.join("+"), forms));
                }
                if forms.iter().all(|f| {
                    a.analyze(f).iter().any(|c| kokten::alphabet::turkish_lowercase(&c.root) == base && c.morphs == ms)
                }) {
                    back_ok += 1;
                }
            }
        }
    }
    println!("üretim: {gen_ok}/{total} hücre beklenen yazımı üretti, {back_ok}/{total} hücrede tüm üretimler geri çözüldü");
    for f in fails.iter().take(20) {
        println!("  ÜRETİM FARKI {f}");
    }
    assert!(gen_ok as f64 >= 0.97 * total as f64);
    assert_eq!(back_ok, total);
}
