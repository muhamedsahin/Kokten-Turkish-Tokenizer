//! `kokten` komut satırı aracı.
//!
//! ```text
//! kokten analyze Gözlükçülerimizden kitabı
//! kokten segment "Sen geldiğinde çay hazırdı." --profile document
//! kokten encode "Evlerimizden geldik." --tokens
//! kokten decode 12 345 678
//! kokten generate kitap PL+P1SG+ABL
//! kokten tokenize-file derlem.txt cikti.bin [--gpu]
//! kokten train-vocab derlem.txt --size 64000 --out sozluk.json
//! kokten bench derlem.txt [--gpu]
//! kokten gpu-info
//! ```

use kokten::{Analyzer, Profile, Tokenizer, TokenizerConfig, Vocab};
use std::io::{Read, Write};
use std::sync::Arc;
use std::time::Instant;

const HELP: &str = "Kökten — Türkçe kök/ek farkındalıklı tokenizer

KULLANIM:
  kokten analyze <sözcük...>          Bağlamsız çözümler (stdin'den de okur)
  kokten text <metin>                 Metni bağlamla çözümle (her sözcük için seçilen çözüm)
  kokten segment <metin>              Yüzey parçaları: Göz·lük·çü·ler·imiz·den
  kokten encode <metin>               Kimlikler (--tokens: yüzeyler, --offsets: aralıklar)
  kokten decode <kimlik...>           Kimliklerden metin
  kokten generate <kök> <EK+EK...>    Biçim üretimi: kitap PL+P1SG+ABL → kitaplarımdan
  kokten tokenize-file <giriş> <çıkış.bin> [--gpu]   Satır satır kodla, u32 LE yaz
  kokten train-vocab <derlem> --size N --out <dosya.json>
  kokten build-vocab --out <dosya.json> [--merges N]
  kokten bench <dosya> [--gpu]        Hız ölçümü
  kokten gpu-info                     CUDA aygıt bilgisi

SEÇENEKLER:
  --profile stable|causal|document    Bağlam profili (varsayılan: analyze/text/segment için document, encode için stable)
  --vocab <dosya.json>                Özel sözlük
  --json                              JSON çıktı
  --bos --eos                         Başlangıç/bitiş kimliği ekle
";

struct Args {
    pos: Vec<String>,
    flags: std::collections::HashMap<String, Option<String>>,
}

impl Args {
    fn parse() -> Args {
        let mut pos = Vec::new();
        let mut flags = std::collections::HashMap::new();
        let raw: Vec<String> = std::env::args().skip(1).collect();
        let takes_value = ["--profile", "--vocab", "--size", "--out", "--merges", "--device", "--bpe-share", "--min-count"];
        let mut i = 0;
        while i < raw.len() {
            let a = &raw[i];
            if a.starts_with("--") {
                if takes_value.contains(&a.as_str()) && i + 1 < raw.len() {
                    flags.insert(a.clone(), Some(raw[i + 1].clone()));
                    i += 2;
                    continue;
                }
                flags.insert(a.clone(), None);
            } else {
                pos.push(a.clone());
            }
            i += 1;
        }
        Args { pos, flags }
    }
    fn has(&self, f: &str) -> bool {
        self.flags.contains_key(f)
    }
    fn get(&self, f: &str) -> Option<&str> {
        self.flags.get(f).and_then(|v| v.as_deref())
    }
}

fn read_stdin() -> String {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).ok();
    s
}

fn tokenizer(args: &Args, default_profile: Profile) -> Tokenizer {
    let vocab = match args.get("--vocab") {
        Some(p) => Arc::new(Vocab::load(std::path::Path::new(p)).unwrap_or_else(|e| die(&format!("sözlük yüklenemedi: {e}")))),
        None => Arc::new(kokten::vocab::default_vocab().clone()),
    };
    let cfg = TokenizerConfig {
        profile: args.get("--profile").and_then(Profile::parse).unwrap_or(default_profile),
        add_bos: args.has("--bos"),
        add_eos: args.has("--eos"),
        ..Default::default()
    };
    Tokenizer::with_vocab(vocab, cfg)
}

fn die(msg: &str) -> ! {
    eprintln!("hata: {msg}");
    std::process::exit(2)
}

fn text_arg(args: &Args, skip: usize) -> String {
    if args.pos.len() > skip {
        args.pos[skip..].join(" ")
    } else {
        read_stdin()
    }
}

fn main() {
    let args = Args::parse();
    let cmd = args.pos.first().map(|s| s.as_str()).unwrap_or("help");
    let json = args.has("--json");
    match cmd {
        "analyze" | "çözümle" => {
            let an = Analyzer::global();
            let words: Vec<String> = if args.pos.len() > 1 { args.pos[1..].to_vec() } else { read_stdin().split_whitespace().map(String::from).collect() };
            for w in words {
                let cands = an.analyze(&w);
                if json {
                    println!("{}", serde_json::to_string(&cands).unwrap());
                    continue;
                }
                println!("{w}");
                for (k, a) in cands.iter().enumerate() {
                    println!(
                        "  {}{:>5.1}%  {:<28} kök={} ({}) sözlükbirim={} tür={} [{}]{}",
                        if k == 0 { "★" } else { " " },
                        a.prob * 100.0,
                        a.segmentation(),
                        a.root,
                        a.root_pos,
                        a.lemma,
                        a.upos,
                        a.morph_string(),
                        if a.guessed { "  (tahmin)" } else { "" }
                    );
                }
            }
        }
        "text" | "metin" => {
            let an = Analyzer::global();
            let p = args.get("--profile").and_then(Profile::parse).unwrap_or(Profile::Document);
            let text = text_arg(&args, 1);
            let ua = an.analyze_text(&text, p);
            if json {
                println!("{}", serde_json::to_string(&ua).unwrap());
                return;
            }
            for u in &ua {
                if let Some(b) = u.best() {
                    println!("{:<22} {:<30} kök={:<12} [{}]", u.text, b.segmentation(), b.root, b.morph_string());
                }
            }
        }
        "segment" | "böl" => {
            let an = Analyzer::global();
            let p = args.get("--profile").and_then(Profile::parse).unwrap_or(Profile::Document);
            let text = text_arg(&args, 1);
            let pieces = an.segment_text(&text, p);
            if json {
                println!("{}", serde_json::to_string(&pieces).unwrap());
                return;
            }
            let mut out = String::new();
            for (i, pc) in pieces.iter().enumerate() {
                let prev_word = i > 0 && matches!(pieces[i - 1].kind, kokten::PieceKind::Root | kokten::PieceKind::Suffix | kokten::PieceKind::Apostrophe | kokten::PieceKind::Number);
                if prev_word && matches!(pc.kind, kokten::PieceKind::Suffix | kokten::PieceKind::Apostrophe) {
                    out.push('·');
                }
                out.push_str(&pc.text);
            }
            println!("{out}");
        }
        "encode" | "kodla" => {
            let tok = tokenizer(&args, Profile::Stable);
            let text = text_arg(&args, 1);
            let enc = tok.encode(&text);
            if json {
                println!("{}", serde_json::to_string(&serde_json::json!({"ids": enc.ids, "offsets": enc.offsets, "tokens": tok.tokens(&enc)})).unwrap());
            } else if args.has("--tokens") {
                println!("{}", tok.tokens(&enc).iter().map(|t| format!("{t:?}")).collect::<Vec<_>>().join(" "));
            } else if args.has("--offsets") {
                for (i, id) in enc.ids.iter().enumerate() {
                    println!("{id}\t{:?}\t{}..{}", tok.id_to_token(*id), enc.offsets[i].0, enc.offsets[i].1);
                }
            } else {
                println!("{}", enc.ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
            }
        }
        "decode" | "çöz" => {
            let tok = tokenizer(&args, Profile::Stable);
            let ids: Vec<u32> = if args.pos.len() > 1 {
                args.pos[1..].iter().filter_map(|s| s.parse().ok()).collect()
            } else {
                read_stdin().split_whitespace().filter_map(|s| s.parse().ok()).collect()
            };
            print!("{}", tok.decode(&ids));
            println!();
        }
        "generate" | "üret" => {
            if args.pos.len() < 3 {
                die("kullanım: kokten generate <kök> <EK+EK...>");
            }
            let an = Analyzer::global();
            let ms: Vec<&str> = args.pos[2].split('+').collect();
            let forms = an.generate(&args.pos[1], &ms);
            if forms.is_empty() {
                println!("(üretilemedi: ek dizisi bu kök için geçerli değil)");
            }
            for f in forms {
                println!("{f}");
            }
        }
        "tokenize-file" => {
            if args.pos.len() < 3 {
                die("kullanım: kokten tokenize-file <giriş> <çıkış.bin> [--gpu]");
            }
            let tok = tokenizer(&args, Profile::Stable);
            let t0 = Instant::now();
            let data = std::fs::read_to_string(&args.pos[1]).unwrap_or_else(|e| die(&e.to_string()));
            let lines: Vec<&str> = data.split_inclusive('\n').collect();
            #[cfg(feature = "gpu")]
            if args.has("--gpu") {
                let gpu = kokten::gpu::Gpu::new(&tok.analyzer.tables).unwrap_or_else(|e| die(&e.to_string()));
                let st = tok.prefill_gpu(&gpu, &lines).unwrap_or_else(|e| die(&e.to_string()));
                eprintln!("GPU: {} benzersiz sözcük, çekirdek {:.3} sn", st.unique_words, st.seconds_gpu);
            }
            let encs = tok.encode_batch_ids(&lines);
            let mut out = std::io::BufWriter::new(std::fs::File::create(&args.pos[2]).unwrap_or_else(|e| die(&e.to_string())));
            let mut n = 0usize;
            for e in &encs {
                for id in e {
                    out.write_all(&id.to_le_bytes()).unwrap();
                }
                n += e.len();
            }
            out.flush().unwrap();
            let el = t0.elapsed().as_secs_f64();
            eprintln!("{} satır, {} bayt → {} token ({:.1} MB/s), yazıldı: {}", lines.len(), data.len(), n, data.len() as f64 / 1e6 / el, args.pos[2]);
        }
        "train-vocab" => {
            if args.pos.len() < 2 {
                die("kullanım: kokten train-vocab <derlem> --size N --out <dosya.json>");
            }
            let data = std::fs::read_to_string(&args.pos[1]).unwrap_or_else(|e| die(&e.to_string()));
            let lines: Vec<&str> = data.lines().collect();
            let cfg = kokten::TrainConfig {
                vocab_size: args.get("--size").and_then(|s| s.parse().ok()).unwrap_or(64_000),
                bpe_share: args.get("--bpe-share").and_then(|s| s.parse().ok()).unwrap_or(0.12),
                min_count: args.get("--min-count").and_then(|s| s.parse().ok()).unwrap_or(2),
                ..Default::default()
            };
            let t0 = Instant::now();
            let v = kokten::train_vocab(Analyzer::global(), &lines, &cfg);
            let out = args.get("--out").unwrap_or("kokten-vocab.json");
            v.save(std::path::Path::new(out)).unwrap();
            eprintln!("{} → {out} ({:.1} sn)", v.stats(), t0.elapsed().as_secs_f64());
        }
        "build-vocab" => {
            let merges = args.get("--merges").and_then(|s| s.parse().ok()).unwrap_or(8000);
            let v = Vocab::build_from_lexicon(Analyzer::global(), merges);
            let out = args.get("--out").unwrap_or("kokten-tr.json");
            v.save(std::path::Path::new(out)).unwrap();
            eprintln!("{} → {out}", v.stats());
        }
        "bench" => {
            let data = if args.pos.len() > 1 { std::fs::read_to_string(&args.pos[1]).unwrap_or_else(|e| die(&e.to_string())) } else { read_stdin() };
            bench(&args, &data);
        }
        "gpu-info" => {
            #[cfg(feature = "gpu")]
            {
                if !kokten::gpu::Gpu::available() {
                    println!("CUDA aygıtı bulunamadı");
                    return;
                }
                match kokten::gpu::Gpu::new(&Analyzer::global().tables) {
                    Ok(g) => println!("{}", g.info()),
                    Err(e) => println!("{e}"),
                }
            }
            #[cfg(not(feature = "gpu"))]
            println!("bu derleme GPU desteği olmadan yapıldı");
        }
        "version" | "--version" => println!("kokten {}", kokten::VERSION),
        _ => print!("{HELP}"),
    }
    let _ = std::io::stdout().lock().flush();
}

fn bench(args: &Args, data: &str) {
    let t0 = Instant::now();
    let tok = tokenizer(args, Profile::Stable);
    let _ = tok.encode("ısınma");
    println!("kurulum: {:.0} ms, sözlük {} kimlik", t0.elapsed().as_secs_f64() * 1e3, tok.vocab_size());
    let mb = data.len() as f64 / 1e6;
    let lines: Vec<&str> = data.split_inclusive('\n').collect();
    // tek iş parçacığı, soğuk ve ılık
    let t = Instant::now();
    let e = tok.encode(data);
    let cold = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let e2 = tok.encode(data);
    let warm = t.elapsed().as_secs_f64();
    assert_eq!(e.ids, e2.ids);
    assert_eq!(tok.decode_bytes(&e.ids), data.as_bytes(), "kayıpsızlık bozuldu");
    let words = kokten::pretok::segment(data).iter().filter(|s| s.kind == kokten::pretok::SegKind::Word).count().max(1);
    println!("veri: {:.2} MB, {} sözcük, {} token ({:.3} token/sözcük)", mb, words, e.ids.len(), e.ids.len() as f64 / words as f64);
    println!("tek çekirdek: soğuk {:.1} MB/s, ılık {:.1} MB/s", mb / cold, mb / warm);
    let fresh = tokenizer(args, Profile::Stable);
    let t = Instant::now();
    let cpu_lines = fresh.encode_batch_ids(&lines);
    let el = t.elapsed().as_secs_f64();
    println!("{} çekirdek (soğuk önbellek): {:.1} MB/s", rayon::current_num_threads(), mb / el);
    let t = Instant::now();
    let _ = fresh.encode_batch_ids(&lines);
    let el = t.elapsed().as_secs_f64();
    println!("{} çekirdek (ılık önbellek): {:.1} MB/s", rayon::current_num_threads(), mb / el);
    #[cfg(feature = "gpu")]
    if args.has("--gpu") {
        match kokten::gpu::Gpu::new(&tok.analyzer.tables) {
            Ok(gpu) => {
                println!("GPU: {}", gpu.info());
                let g = tokenizer(args, Profile::Stable);
                let t = Instant::now();
                let st = g.prefill_gpu(&gpu, &lines).unwrap();
                let pre = t.elapsed().as_secs_f64();
                let t = Instant::now();
                let out = g.encode_batch_ids(&lines);
                let enc = t.elapsed().as_secs_f64();
                assert_eq!(out, cpu_lines, "GPU yolu CPU ile aynı kimlikleri vermeli");
                println!("GPU yolu kimlikleri CPU ile birebir aynı ({} satır)", out.len());
                println!(
                    "  ön-çözümleme dağılımı: toplama {:.0} ms, GPU {:.0} ms, doldurma {:.0} ms (CPU'ya düşen {} sözcük)",
                    st.seconds_collect * 1e3,
                    st.seconds_gpu * 1e3,
                    st.seconds_fill * 1e3,
                    st.cpu_fallback
                );
                println!(
                    "GPU ön-çözümleme: {} benzersiz sözcük, çekirdek {:.2} ms ({:.1} M sözcük/sn), toplam ön-çözümleme {:.0} ms; ardından kodlama {:.1} MB/s; uçtan uca {:.1} MB/s",
                    st.unique_words,
                    st.seconds_gpu * 1e3,
                    st.unique_words as f64 / st.seconds_gpu / 1e6,
                    pre * 1e3,
                    mb / enc,
                    mb / (pre + enc)
                );
            }
            Err(e) => println!("GPU kullanılamadı: {e}"),
        }
    }
}
