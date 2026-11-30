# 10. Ölçümler ve sınırlamalar

> Doğruluk sayıları `plan/veri` tablolarındandır. Plan bu tabloları **geliştirme verisi** olarak tanımlar; kör sınav değildir. Zemberek, TRmorph, Morpheus ya da derlemde eğitilmiş BPE/Unigram ile aynı belgeler üzerinde karşılaştırma henüz yapılmadı.

## Biçimbilim

| Sınama | Sonuç |
|---|---|
| Ad çekim çizelgesi — doğru çözüm aday listesinde | 312 / 312 (ilk sırada 270) |
| Fiil çekim çizelgesi — doğru çözüm aday listesinde | 260 / 260 (ilk sırada 244) |
| Üretimden analize dönüş | 572 / 572 üretildi, 572 / 572 geri çözüldü |
| Bağlamlı 62 hedef — yüzey bölümleme | 62 / 62 |
| Bağlamlı 62 hedef — tam çözüm (belge profili) | 61 / 62 |
| Bağlamlı 62 hedef — doğru çözüm aday listesinde | 62 / 62 |

```bash
cargo test --release -p kokten --test plan_data -- --nocapture
```

## İç sınır P/R/F1 (267 sözcük)

| Yöntem | P | R | F1 | Tam eşleşme |
|---|---|---|---|---|
| Kökten (belge bağlamı) | 0.992 | 0.984 | **0.988** | **97.0%** |
| Kökten (bağlamsız) | 0.989 | 0.973 | 0.981 | 95.9% |
| Saf BPE (8k) | 0.608 | 0.585 | 0.596 | 42.3% |
| Saf BPE (32k) | 0.614 | 0.552 | 0.581 | 40.1% |
| Karakter düzeyi | 0.236 | 1.000 | 0.381 | 0.0% |

```bash
cargo run --release -p kokten --example boundary_eval
```

## Hız

Intel dizüstü (16 iş parçacığı), RTX 3070 Laptop. Ölçüm sırasında başka uygulamalar CPU'nun ~%60'ını ve GPU'yu kullanıyordu; sayılar ±%30 oynadı.

| Ölçüm | Sonuç |
|---|---|
| Kurulum | ~0.19 s |
| Soğuk çözümleme, tek çekirdek | ~4.3–4.9 µs/sözcük |
| Ön bölütleme | ~105–127 MB/s |
| Kodlama, tek çekirdek (ılık) | ~42–47 MB/s |
| Kodlama, 16 çekirdek (ılık) | ~150–280 MB/s |
| Çözme, tek çekirdek | ~230–280 MB/s |
| Python `encode_batch_flat` / `encode_batch` | ~86 / ~49 MB/s |
| GPU benzersiz sözcük çözümleme | 6.58 M sözcük/s |

```bash
cargo bench -p kokten
cargo run --release -p kokten --example gpu_bench
kokten bench derlem.txt --gpu
```

## Bilinen sınırlamalar

- **Kör sınav ve rakip karşılaştırması yok.**
- **Sıklık önseli editoryaldir** (`sik_kokler.txt`); derlem sayımı değildir. Nadir sözlük girdisi ile üretken çözüm arasındaki seçim bazen yanılabilir.
- **Opak sözcük listesi küçüktür.** Biçimsel türetim doğrulaması gerçek dışı etimoloji üretebilir; `examples/split_audit` bölünen sözlük girdilerini listeler.
- **Anlamsal ayrımlar**: dönüşlü/edilgen (`aynada tarandı`), `evleri` (PL+P3SG / P3PL / PL+ACC). Adaylar her zaman korunur.
- **Kapsam**: çağdaş Türkiye Türkçesi ölçünlü yazı. Ağız ve günlük yazım (`gelicem`) için düzeltme önerisi yok; kayıpsız taşınır. Çok sözcüklü birleşikler (`can suyu`) tek birim değil.
- **Dil modeli deneyi yapılmadı.**
- Hugging Face `transformers` sarmalayıcısı yok.
