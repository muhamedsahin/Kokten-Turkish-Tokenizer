<div align="center">

# 🌳 Kökten

### Türkçe için kök ve ek farkındalıklı, kayıpsız, GPU destekli tokenizer

**Rust çekirdek · Python paketi · komut satırı aracı · CUDA çekirdeği**

![Rust](https://img.shields.io/badge/Rust-çekirdek-orange?logo=rust)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![CUDA](https://img.shields.io/badge/CUDA-sm__75%2B-76B900?logo=nvidia)
![Lisans](https://img.shields.io/badge/lisans-Apache--2.0-green)

[![PyPI](https://img.shields.io/pypi/v/kokten?logo=pypi&label=PyPI)](https://pypi.org/project/kokten/)
[![crates.io](https://img.shields.io/crates/v/kokten?logo=rust&label=crates.io)](https://crates.io/crates/kokten)
[![docs.rs](https://img.shields.io/docsrs/kokten?label=docs.rs)](https://docs.rs/kokten)

</div>

```text
Gözlükçülerimizden  →  Göz · lük · çü · ler · imiz · den
                       kök = göz   sözlükbirim = gözlükçü
                       [NESS, AGENT_CI, PL, P1PL, ABL]
```

Sıradan tokenizer'lar Türkçe sözcükleri harf istatistiğine göre rastgele yerlerden böler. **Kökten** önce sözcüğün kökünü ve ek zincirini Türkçe dilbilgisiyle çözümler, sonra her kökü ve eki ayrı bir token yapar. Kimliklerden özgün metin **bayt bayt** geri gelir.

| | Saf BPE | **Kökten** |
|---|---|---|
| Bölme ölçütü | harf çiftlerinin sıklığı | kök + ek dilbilgisi (`ev` · `ler` · `imiz` · `den`) |
| İç sınır F1 (plan verisi, 267 sözcük) | 0.596 | **0.988** |
| Kök, ek işlevi, sözlükbirim | — | ✅ |
| Kayıpsız (`decode(encode(x)) == x`) | ✅ | ✅ |

---

## ✨ Öne çıkanlar

- 🧠 **Gerçek biçimbilim** — 46.818 sözlük girdisi, 107 ek işlevi, 48 durumlu ek dizilimi grafiği. Ünlü uyumu, ünsüz benzeşmesi, yumuşama (`kitab+ım`), ünlü düşmesi (`burn+um`), ikizleşme (`hakk+ı`), zamir n'si (`o+nlar`), `ban+a`, `bekli+yor`…
- 🎯 **Bağlam** — aynı yazım, farklı çözüm: `Sen geldiğ·in·de` / `Ece geldiğ·i·nde`, `Ela'nın kitab·ı` (iyelik) / `Kitab·ı rafa koydum` (belirtme).
- 🔁 **Biçim üretimi** — `kitap + PL+P1SG+ABL → kitaplarımdan`.
- 🔒 **Kayıpsız** — emoji, URL, e-posta, ayrışık harfler, CRLF, rakamlar; her token sabit bayt yüzeyli, metinden asla kontrol kimliği üretilmez.
- ⚡ **Hızlı** — tek çekirdekte ~45 MB/s, 16 çekirdekte 150–280 MB/s kodlama; popcount trie, önceden derlenmiş ses tabloları, iki düzeyli önbellek.
- 🚀 **GPU** — RTX 3070'te 6,58 M sözcük/sn çözümleme (tek çekirdeğin ×32'si), CPU ile **birebir aynı** sonuç. Derlemede CUDA gerekmez.
- 🐍 **Kolay kullanım** — `pip` ile kurulur, tek satırla çalışır, NumPy çıktısı verir.

---

## 📦 Kurulum

| Ne için | Komut |
|---|---|
| 🐍 Python kütüphanesi | `pip install kokten` |
| 🦀 Rust kütüphanesi | `cargo add kokten` |
| 💻 Komut satırı aracı | `cargo install kokten-cli` |

```bash
pip install kokten            # NumPy yardımcıları için: pip install "kokten[numpy]"
```

> Windows için hazır wheel vardır (Python 3.9+). Linux ve macOS'ta `pip` paketi kaynaktan derler; bunun için [Rust](https://rustup.rs) kurulu olmalıdır. GPU desteği aynı pakettedir, ek kurulum gerekmez (yalnız NVIDIA sürücüsü).

## 🚀 Hızlı başlangıç

```python
import kokten

# Biçimbilimsel çözümleme
an = kokten.Analyzer()
a = an.best("Gözlükçülerimizden")
print(a["segmentation"])   # Göz+lük+çü+ler+imiz+den
print(a["root"], a["lemma"], a["morphs"])
# göz gözlükçü ['NESS', 'AGENT_CI', 'PL', 'P1PL', 'ABL']

# Bağlamla
an.analyze_text("Sen geldiğinde çay hazırdı.")[1]["best"]["segmentation"]   # gel+diğ+in+de
an.analyze_text("Ece geldiğinde çay hazırdı.")[1]["best"]["segmentation"]   # gel+diğ+i+nde

# Biçim üretimi
kokten.generate("oku", "NEG+PROG+COP_PAST+AGR1PL_B")   # ['okumuyorduk']

# Dil modeli tokenizer'ı
tok = kokten.Tokenizer()
enc = tok.encode("Evlerimizden geldik.")
print(enc.tokens)   # ['Ev', 'ler', 'imiz', 'den', ' gel', 'di', 'k', '.']
print(tok.decode(enc.ids))   # Evlerimizden geldik.

# Toplu ve NumPy
ids, mask = kokten.pad_batch(tok, ["Kitabı rafa koydum.", "Ela’nın kitabı rafta kaldı."])

# GPU (varsa)
if kokten.gpu_available():
    tok.enable_gpu()
    ids = tok.encode_batch_gpu(["Gözlükçülerimizden biri geldi."])
```

### Komut satırı

```bash
cargo install kokten-cli      # `kokten` komutunu kurar
```

```text
$ kokten segment "Gözlükçülerimizden biri, Ankara’ya 2024'te gelmeyebilirdi."
Göz·lük·çü·ler·imiz·den bir·i, Ankara·’·ya 2024·'·te gel·me·yebil·ir·di.

$ kokten encode --tokens "Evlerimizden geldik."
"Ev" "ler" "imiz" "den" " gel" "di" "k" "."

$ kokten generate git FUT+AGR1SG_A
gideceğim
```

### Rust

```bash
cargo add kokten              # GPU desteği olmadan: cargo add kokten --no-default-features
```

```rust
use kokten::{Analyzer, Tokenizer};

let a = Analyzer::global().best("Gözlükçülerimizden");
assert_eq!(a.segmentation(), "Göz+lük+çü+ler+imiz+den");

let tok = Tokenizer::new();
let enc = tok.encode("Evlerimizden geldik.");
assert_eq!(tok.decode(&enc.ids), "Evlerimizden geldik.");
```

---

## 📚 Belgeler

| Belge | İçerik |
|---|---|
| [Kurulum](https://github.com/muhamedsahin/Turkish-Tokenizer/blob/main/docs/01-kurulum.md) | Python, Rust, CLI kurulumu |
| [Python ile kullanım](https://github.com/muhamedsahin/Turkish-Tokenizer/blob/main/docs/02-python.md) | Tüm Python API'si, NumPy, GPU, veri hazırlığı |
| [Rust ile kullanım](https://github.com/muhamedsahin/Turkish-Tokenizer/blob/main/docs/03-rust.md) | Kütüphane API'si |
| [Komut satırı](https://github.com/muhamedsahin/Turkish-Tokenizer/blob/main/docs/04-komut-satiri.md) | Tüm `kokten` komutları |
| [Dilbilgisi](https://github.com/muhamedsahin/Turkish-Tokenizer/blob/main/docs/05-dilbilgisi.md) | Ek adları, şemalar, ses kuralları |
| [Nasıl çalışır?](https://github.com/muhamedsahin/Turkish-Tokenizer/blob/main/docs/06-nasil-calisir.md) | Mimari, arama, puanlama, bağlam |
| [GPU](https://github.com/muhamedsahin/Turkish-Tokenizer/blob/main/docs/07-gpu.md) | CUDA yolu ve eşitlik güvencesi |
| [Sözlük eğitimi](https://github.com/muhamedsahin/Turkish-Tokenizer/blob/main/docs/08-sozluk-egitimi.md) | Kendi derleminizle sözlük |
| [Token sözleşmesi](https://github.com/muhamedsahin/Turkish-Tokenizer/blob/main/docs/09-token-sozlesmesi.md) | Kayıpsızlık kuralları |
| [Ölçümler ve sınırlamalar](https://github.com/muhamedsahin/Turkish-Tokenizer/blob/main/docs/10-olcumler.md) | Doğruluk, hız, bilinen eksikler |

---

## 🏗️ Nasıl çalışır? (kısaca)

```text
metin ─► ön bölütleme ─► önbellek ─► Türkçe katlama ─► kök trie'si + ek grafiği araması ─► bağlam ─► token kimlikleri
         (URL, sayı,     (L1 + L2)   (I→ı, İ→i)         (önceden derlenmiş ses tabloları)   (isteğe   (parça içi BPE,
          emoji, kesme)                                  CPU ve GPU'da aynı                  bağlı)    bayt geri dönüşü)
```

1. **Sözlük** her kökün yüzey değişkelerini üretir: `kitap`/`kitab`, `burun`/`burn`, `hak`/`hakk`, `ben`/`ban`.
2. **Ses anahtarı** (son ünlü, son ses, özel sınıf) tek bayta sığar; her ekin her anahtardaki yüzeyi başta bir kez hesaplanır.
3. **Arama** kök adaylarından ek grafiğinde ilerler; en düşük maliyetli çözüm seçilir.
4. **Bağlam** zamir uyumu, tamlayan–iyelik, cümle sonu yüklem gibi özelliklerle adayları yeniden sıralar.
5. **Kodlayıcı** her parçayı sabit bayt yüzeyli bir kimliğe çevirir.

Ayrıntı: [docs/06-nasil-calisir.md](https://github.com/muhamedsahin/Turkish-Tokenizer/blob/main/docs/06-nasil-calisir.md)

---

## 📊 Sonuçlar

| Sınama (plan verisi) | Sonuç |
|---|---|
| Ad + fiil çekim çizelgesi (doğru çözüm aday listesinde) | 572 / 572 |
| Üretip geri çözümleme | 572 / 572 |
| Bağlamlı örnekler: bölümleme / tam çözüm | 62 / 62 · 61 / 62 |
| İç sınır F1 | **0.988** (saf BPE: 0.596) |
| GPU = CPU (954.627 sözcük) | 0 fark |

> ⚠️ Bu sayılar planın **geliştirme verisinden** gelir, kör sınav değildir. Rakip çözümleyicilerle (Zemberek, TRmorph, Morpheus) karşılaştırma henüz yapılmadı. Ayrıntı ve bilinen sınırlamalar: [docs/10-olcumler.md](https://github.com/muhamedsahin/Turkish-Tokenizer/blob/main/docs/10-olcumler.md)

---

## 🗂️ Proje yapısı

```text
crates/
  kokten/        Rust çekirdeği (çözümleyici, tokenizer, GPU)
  kokten-cli/    `kokten` komut satırı aracı
  kokten-py/     Python paketi (pyo3 + maturin)
docs/            kullanım ve mimari belgeleri
plan/            araştırma planı ve veri tabloları
tests_py/        Python sınamaları
```

## 🛠️ Kaynaktan derleme

```bash
git clone https://github.com/muhamedsahin/Turkish-Tokenizer.git
cd Turkish-Tokenizer
pip install maturin numpy
cd crates/kokten-py && maturin develop --release && cd ../..   # Python
cargo build --release -p kokten-cli                            # ./target/release/kokten
```

## 🧪 Sınamalar

```bash
cargo test --release --workspace --exclude kokten-py
pytest tests_py
cargo run --release -p kokten --example boundary_eval
```

## 📜 Lisans ve atıf

Kod: **Apache-2.0** ([LICENSE](https://github.com/muhamedsahin/Turkish-Tokenizer/blob/main/LICENSE)).

Söz varlığı: [google-research/turkish-morphology](https://github.com/google-research/turkish-morphology) (Apache-2.0) — Adnan Öztürel, Tolga Kayadelen, Işın Demirşahin (2019), *A Syntactically Expressive Morphological Analyzer for Turkish*, FSMNLP. Ayrıntı: `crates/kokten/data/lexicon/`.
