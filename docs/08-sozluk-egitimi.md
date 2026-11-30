# 8. Sözlük eğitimi

Gömülü sözlük (`kokten-tr.json`, 108.733 kimlik) **derlem görmeden** sözlükten kurulmuştur. Bir dil modeli eğitecekseniz kendi derleminizle sözlük eğitmeniz önerilir.

## Komutlar

```bash
kokten train-vocab derlem.txt --size 64000 --out sozluk.json
kokten encode --vocab sozluk.json "Evlerimizden geldik."
```

```python
lines = open("derlem.txt", encoding="utf-8").read().splitlines()
print(kokten.train_vocab(lines, "sozluk.json", vocab_size=64000, bpe_share=0.12, min_count=2))
tok = kokten.Tokenizer(vocab="sozluk.json")
```

| Parametre | Varsayılan | Anlam |
|---|---|---|
| `vocab_size` | 64000 | Hedef kimlik sayısı (kontrol + bayt dahil) |
| `bpe_share` | 0.12 | Bütçenin parça içi BPE'ye ayrılan oranı |
| `min_count` | 2 | Sözlüğe girmek için en düşük sıklık |

## Nasıl çalışır?

1. **Zorunlu katman**: 16 kontrol kimliği, 256 bayt, Türkçe karakterler, noktalama, boşluk dizileri ve **tüm ek yüzeyleri** (tamamı büyük harfli biçimleriyle birlikte). Ekler hiçbir zaman BPE'ye bırakılmaz.
2. **Sıklık katmanı**: Derlem Kökten ile bölümlenir. Kök parçaları (`" kitap"`, `"Kitap"`, `"kitab"`…) sıklık sırasıyla eklenir.
3. **BPE katmanı**: Sözlüğe girmeyen parçaların **içinde** birleştirmeler öğrenilir. Birleştirmeler biçimbirim sınırını hiçbir zaman aşmaz.

## Sözlük dosyası

JSON biçimindedir:

```json
{
  "format": "kokten-vocab", "version": 1, "name": "...",
  "tokens": [ {"t": "<pad>", "k": "special"}, {"b": "ff", "k": "byte"}, {"t": " kitap", "k": "root"}, ... ],
  "merges": [[a, b, yeni], ...]
}
```

Kimlik = dizideki sıra. Bir kimlik başka bir bayta asla yeniden atanmamalıdır; sözlük değişirse eski modelin kimlikleri eski sözlükle çözülmelidir.

## Varsayılan sözlüğü yeniden üretmek

Dilbilgisi değişirse (yeni ek şablonu vb.):

```bash
cargo run --release -p kokten --example vocab_build
cargo test --release -p kokten embedded_vocab_covers_all_suffixes
```
