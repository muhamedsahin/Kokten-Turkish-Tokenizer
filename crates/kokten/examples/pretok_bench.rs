use kokten::pretok;
use std::time::Instant;
fn main() {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../plan");
    let mut base = String::new();
    for f in ["00_baslangic.txt","02_kok_govde_ve_ek_dilbilgisi.txt","03_ses_uyumu_ve_yuzey_hizalama.txt"] { base.push_str(&std::fs::read_to_string(root.join(f)).unwrap()); }
    let mut big = String::new(); while big.len() < 8_000_000 { big.push_str(&base); }
    let ascii: String = big.chars().map(|c| if c.is_ascii() { c } else { 'x' }).collect();
    let mut out = Vec::new();
    for (name, t) in [("türkçe", &big), ("ascii", &ascii)] {
        pretok::segment_into(t, &mut out);
        let s = Instant::now();
        for _ in 0..5 { pretok::segment_into(t, &mut out); }
        let el = s.elapsed().as_secs_f64() / 5.0;
        println!("{name}: {:.0} MB/s, {} bölüt", t.len() as f64 / 1e6 / el, out.len());
    }
    let s = Instant::now();
    let mut n = 0usize;
    for _ in 0..5 { for b in big.bytes() { if b == b' ' { n += 1; } } }
    println!("yalın bayt döngüsü: {:.0} MB/s ({n})", big.len() as f64 * 5.0 / 1e6 / s.elapsed().as_secs_f64());
}
