//! Hız ölçümü: cargo bench -p kokten  (ya da: cargo run --release --example ... )
//! Derlem: plan klasöründeki Türkçe düzyazı (tekrarlanarak ~8 MB).
use kokten::*;
use std::time::Instant;

fn corpus() -> String {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../plan");
    let mut s = String::new();
    for e in std::fs::read_dir(&root).unwrap() {
        let p = e.unwrap().path();
        if p.extension().map(|x| x == "txt").unwrap_or(false) {
            s.push_str(&std::fs::read_to_string(&p).unwrap());
            s.push('\n');
        }
    }
    let ctx = std::fs::read_to_string(root.join("veri/baglamli_cozumler.txt")).unwrap();
    for l in ctx.lines().skip(1) {
        s.push_str(l.split('\t').nth(1).unwrap_or(""));
        s.push('\n');
    }
    s
}

fn main() {
    let base = corpus();
    let t0 = Instant::now();
    let tok = Tokenizer::new();
    println!("kurulum (çözümleyici + sözlük): {:?}", t0.elapsed());
    let an = Analyzer::global();

    // benzersiz sözcükler: soğuk çözümleme hızı
    let segs = pretok::segment(&base);
    let mut uniq: Vec<&str> = segs.iter().filter(|s| s.kind == pretok::SegKind::Word).map(|s| s.text(&base)).collect();
    uniq.sort();
    uniq.dedup();
    let folded: Vec<_> = uniq.iter().filter_map(|w| alphabet::fold(w)).collect();
    let t = Instant::now();
    let mut found = 0usize;
    let reps = 5;
    for _ in 0..reps {
        for f in &folded {
            if an.raw_best(f).is_some() {
                found += 1;
            }
        }
    }
    let el = t.elapsed().as_secs_f64();
    println!(
        "soğuk çözümleme (tek çekirdek): {} benzersiz sözcük, {:.0} sözcük/sn, {:.2} µs/sözcük",
        folded.len(),
        (folded.len() * reps) as f64 / el,
        el * 1e6 / (folded.len() * reps) as f64
    );
    let _ = found;

    // büyük derlem
    let mut big = String::new();
    while big.len() < 8_000_000 {
        big.push_str(&base);
    }
    let mb = big.len() as f64 / 1e6;
    let words = pretok::segment(&big).iter().filter(|s| s.kind == pretok::SegKind::Word).count();

    let t = Instant::now();
    let nseg = pretok::segment(&big).len();
    println!("ön bölütleme: {:.1} MB/s ({} bölüt)", mb / t.elapsed().as_secs_f64(), nseg);

    // tek iş parçacığı (önbellek ısınması dahil ilk geçiş + ısınmış ikinci geçiş)
    let t = Instant::now();
    let e = tok.encode(&big);
    let first = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let e2 = tok.encode(&big);
    let warm = t.elapsed().as_secs_f64();
    assert_eq!(e.ids, e2.ids);
    println!("tek iş parçacığı: ilk geçiş {:.1} MB/s, ısınmış {:.1} MB/s ({:.1} M token/sn)", mb / first, mb / warm, e.ids.len() as f64 / warm / 1e6);
    println!("token/sözcük: {:.3}, token/1000 bayt: {:.1}", e.ids.len() as f64 / words as f64, e.ids.len() as f64 * 1000.0 / big.len() as f64);

    // kayıpsızlık
    let t = Instant::now();
    let back = tok.decode_bytes(&e.ids);
    let dt = t.elapsed().as_secs_f64();
    assert_eq!(back, big.as_bytes());
    println!("çözme: {:.0} MB/s (bayt bayt eşit)", mb / dt);

    // çok iş parçacığı: satırlara böl
    let lines: Vec<&str> = big.split_inclusive('\n').collect();
    let _ = tok.encode_batch(&lines); // ısınma
    let t = Instant::now();
    let out = tok.encode_batch(&lines);
    let el = t.elapsed().as_secs_f64();
    let n: usize = out.iter().map(|x| x.ids.len()).sum();
    println!("toplu ({} iş parçacığı): {:.1} MB/s, {:.1} M token/sn", rayon::current_num_threads(), mb / el, n as f64 / el / 1e6);
}
