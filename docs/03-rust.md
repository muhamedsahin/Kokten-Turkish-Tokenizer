# 3. Rust ile kullanım

```bash
cargo add kokten                          # GPU desteğiyle (varsayılan)
cargo add kokten --no-default-features    # yalnız CPU
```

```toml
[dependencies]
kokten = "0.1"
```

Tam API belgesi: [docs.rs/kokten](https://docs.rs/kokten).

## Çözümleme

```rust
use kokten::{Analyzer, Profile};

let an = Analyzer::global();            // süreç boyu paylaşılan örnek (~80 ms kurulum)

let a = an.best("Gözlükçülerimizden");
assert_eq!(a.segmentation(), "Göz+lük+çü+ler+imiz+den");
assert_eq!(a.root, "göz");
assert_eq!(a.lemma, "gözlükçü");
println!("{}", a.gloss());              // Göz:ROOT + lük:NESS + ...

for c in an.analyze("yeme") {           // tüm adaylar
    println!("{:.2} {} {:?}", c.prob, c.segmentation(), c.morphs);
}

let units = an.analyze_text("Sen geldiğinde çay hazırdı.", Profile::Document);
let b = units[1].best().unwrap();
assert_eq!(b.segmentation(), "gel+diğ+in+de");

let forms = an.generate("kitap", &["PL", "P1SG", "ABL"]);
assert_eq!(forms, vec!["kitaplarımdan"]);
```

## Tokenizer

```rust
use kokten::{Tokenizer, TokenizerConfig, Profile, Vocab};
use std::sync::Arc;

let tok = Tokenizer::new();
let enc = tok.encode("Evlerimizden geldik.");
assert_eq!(tok.decode(&enc.ids), "Evlerimizden geldik.");
println!("{:?}", tok.tokens(&enc));

// toplu, tüm çekirdekler (rayon)
let ids: Vec<Vec<u32>> = tok.encode_batch_ids(&["Kitabı rafa koydum.", "Ela’nın kitabı rafta kaldı."]);

// özel ayarlar ve sözlük
let vocab = Arc::new(Vocab::load(std::path::Path::new("sozluk.json")).unwrap());
let cfg = TokenizerConfig { profile: Profile::Causal, add_bos: true, ..Default::default() };
let tok2 = Tokenizer::with_vocab(vocab, cfg);
```

## GPU

```rust
use kokten::{gpu::Gpu, Tokenizer};

let tok = Tokenizer::new();
if Gpu::available() {
    let gpu = Gpu::new(&tok.analyzer.tables)?;
    println!("{}", gpu.info());
    let encs = tok.encode_batch_gpu(&gpu, &texts)?;   // CPU ile birebir aynı
}
```

`gpu` özelliği varsayılan olarak açıktır; yalnız çalışma anında NVIDIA sürücüsünü yükler. Kapatmak için `default-features = false`.

## Alt düzey API

| Öğe | İş |
|---|---|
| `alphabet::fold` | Türkçe küçük harfe katlama, bayt aralıklarını korur |
| `pretok::segment` | Kayıpsız ön bölütleme |
| `search::best` / `search::all` | Ham arama (kök değişkesi + ek adımları) |
| `tables::Tables` | Derlenmiş düz tablolar |
| `vocab::Vocab` | Sözlük yükle/kaydet, `build_from_lexicon` |
| `train::train_vocab` | Derlemden sözlük |

Sonraki: [Komut satırı](04-komut-satiri.md)
