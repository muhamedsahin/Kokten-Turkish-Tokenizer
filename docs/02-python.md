# 2. Python ile kullanım

```bash
pip install kokten
```

```python
import kokten
```

Paket iki ana sınıf sunar:

- **`kokten.Analyzer`** — biçimbilimsel çözümleyici: kök, ekler, sözlükbirim, bağlam.
- **`kokten.Tokenizer`** — dil modelleri için kayıpsız tokenizer: metin ↔ kimlik.

---

## Çözümleyici (`Analyzer`)

### Tek sözcük

```python
an = kokten.Analyzer()

a = an.best("Gözlükçülerimizden")
a["segmentation"]  # 'Göz+lük+çü+ler+imiz+den'
a["root"]          # 'göz'        en küçük taban (kök)
a["lemma"]         # 'gözlükçü'   son sözlükbirim (türetilmiş gövde)
a["upos"]          # 'NOUN'       sözcüğün son türü
a["morphs"]        # ['NESS', 'AGENT_CI', 'PL', 'P1PL', 'ABL']
a["source"]        # 'noun_nn.tsv:...'  kökün sözlükteki kaydı
```

Her parça ham metindeki **bayt** aralığını taşır:

```python
for p in a["pieces"]:
    print(p["text"], p["start"], p["end"], p["kind"], p["morph"])
# Göz   0  4  root    ROOT
# lük   4  8  suffix  NESS
# çü    8 11  suffix  AGENT_CI
# ...
```

### Tüm adaylar

Türkçede aynı yazım birden çok çözüme gidebilir. `analyze` hepsini olasılık sırasıyla döndürür:

```python
for c in an.analyze("yeme"):
    print(f"{c['prob']:.2f}", c["segmentation"], c["morphs"])
# 0.38 ye+me  ['NEG']       (yeme! — olumsuz emir)
# 0.31 ye+me  ['VN_MA']     (yeme alışkanlığı — eylem adı)
# 0.26 yem+e  ['DAT']       (yeme — "yem"e)
```

### Bağlamla çözümleme

```python
an.analyze_text("Sen geldiğinde çay hazırdı.")[1]["best"]["segmentation"]
# 'gel+diğ+in+de'   (sen → 2. tekil iyelik)

an.analyze_text("Ece geldiğinde çay hazırdı.")[1]["best"]["segmentation"]
# 'gel+diğ+i+nde'   (Ece → 3. tekil iyelik)

an.analyze_text("Ela’nın kitabı rafta kaldı.")[1]["best"]["morphs"]   # ['P3SG']
an.analyze_text("Kitabı rafa koydum.")[0]["best"]["morphs"]            # ['ACC']
```

`profile` parametresi:

| Profil | Ne kullanır | Ne zaman |
|---|---|---|
| `"document"` (varsayılan) | Tüm cümle | Çözümleme, arama, etiketleme |
| `"causal"` | Yalnız soldaki sözcükler | Üretici dil modeli (sağ bağlama bakmaz) |
| `"stable"` | Bağlam yok | Aynı sözcük her zaman aynı sonucu alır |

### Metni parçalara bölme

```python
kokten.segment("Masadakileri aldık.")
# ['Masa', 'da', 'ki', 'ler', 'i', ' ', 'al', 'dı', 'k', '.']
```

Parçaların birleşimi her zaman metnin kendisidir.

### Biçim üretimi

```python
kokten.generate("kitap", "PL+P1SG+ABL")                # ['kitaplarımdan']
kokten.generate("burun", "P1SG")                       # ['burnum']
kokten.generate("git", "FUT+AGR1SG_A")                 # ['gideceğim']
kokten.generate("oku", "NEG+PROG+COP_PAST+AGR1PL_B")   # ['okumuyorduk']
```

Ek adlarının tam listesi: `an.morphemes()` ya da [Dilbilgisi](05-dilbilgisi.md).

---

## Tokenizer

### Kodlama ve çözme

```python
tok = kokten.Tokenizer()          # gömülü 108.733 kimlikli sözlük
enc = tok.encode("Evlerimizden geldik.")

enc.tokens    # ['Ev', 'ler', 'imiz', 'den', ' gel', 'di', 'k', '.']
enc.ids       # [..., ..., ...]
enc.offsets   # [(0, 2), (2, 5), ...]  her kimliğin bayt aralığı

tok.decode(enc.ids)   # 'Evlerimizden geldik.'  — her zaman bayt bayt aynı
```

Kısayollar: `tok.encode_ids(text)`, `tok.tokenize(text)`, `tok.decode_bytes(ids)`.

### Seçenekler

```python
tok = kokten.Tokenizer(
    vocab=None,           # kendi sözlüğünüz: "sozluk.json"
    profile="stable",     # "stable" | "causal" | "document"
    add_bos=False,        # başa <s>
    add_eos=False,        # sona </s>
    merge_space=True,     # " kitap" tek token
    split_digits=True,    # rakamlar tek tek
)
```

### Toplu işleme (tüm çekirdekler)

```python
texts = ["Kitabı rafa koydum.", "Ela’nın kitabı rafta kaldı."]

batch = tok.encode_batch(texts)          # list[list[int]], GIL bırakılır
tok.decode_batch(batch)                  # metinler

# NumPy (en hızlı yol)
flat, splits = kokten.encode_batch_numpy(tok, texts)   # uint32 düz dizi + satır sınırları
ids, mask = kokten.pad_batch(tok, texts, max_length=512, pad_id=0)
# ids.shape == mask.shape == (2, en_uzun)
```

### Sözlük bilgileri

```python
tok.vocab_size                 # 108733
tok.id_to_token(1234)
tok.token_to_id(" kitap")
tok.special_tokens()           # [('<pad>', 0), ('<unk>', 1), ('<s>', 2), ('</s>', 3), ...]
tok.get_vocab()                # {yüzey: kimlik}
tok.save_vocab("kopya.json")
```

### GPU

```python
if kokten.gpu_available():
    print(tok.enable_gpu())    # 'NVIDIA GeForce RTX 3070 Laptop GPU (sm_86, 40 SM), tablo 2.8 MB'
    ids = tok.encode_batch_gpu(texts)     # CPU ile birebir aynı sonuç
    stats = tok.prefill_gpu(texts)        # {'unique_words': ..., 'seconds_gpu': ...}
```

Ayrıntı: [GPU](07-gpu.md).

### Kendi sözlüğünü eğitmek

```python
lines = open("derlem.txt", encoding="utf-8").read().splitlines()
kokten.train_vocab(lines, "sozluk.json", vocab_size=64000)
tok = kokten.Tokenizer(vocab="sozluk.json")
```

Ayrıntı: [Sözlük eğitimi](08-sozluk-egitimi.md).

---

## Bir dil modeli için örnek veri hazırlığı

```python
import numpy as np, kokten

tok = kokten.Tokenizer(add_eos=True)
docs = [l for l in open("derlem.txt", encoding="utf-8")]
flat, splits = kokten.encode_batch_numpy(tok, docs)
flat.astype(np.uint32).tofile("egitim.bin")   # tek parça token akışı
print(len(flat), "token")
```

Sonraki: [Rust ile kullanım](03-rust.md)
