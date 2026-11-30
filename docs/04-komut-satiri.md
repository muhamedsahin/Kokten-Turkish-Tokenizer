# 4. Komut satırı (`kokten`)

```bash
cargo install kokten-cli                 # crates.io'dan kurar; `kokten` komutu PATH'e eklenir
# kaynaktan: cargo build --release -p kokten-cli   → ./target/release/kokten
```

Metin argüman olarak verilmezse standart girdiden okunur. Her komut `--json` ile makinece okunur çıktı verir.

## Çözümleme

```text
$ kokten analyze Gözlükçülerimizden yeme
Gözlükçülerimizden
  ★100.0%  Göz+lük+çü+ler+imiz+den      kök=göz (ad) sözlükbirim=gözlükçü tür=NOUN [NESS,AGENT_CI,PL,P1PL,ABL]
yeme
  ★ 37.5%  ye+me                        kök=ye (fiil) sözlükbirim=ye tür=VERB [NEG]
    30.7%  ye+me                        kök=ye (fiil) sözlükbirim=ye tür=NOUN [VN_MA]
    26.2%  yem+e                        kök=yem (ad) sözlükbirim=yem tür=NOUN [DAT]
```

```text
$ kokten text "Ela’nın kitabı rafta kaldı."
Ela’nın                Ela+’+nın                      kök=Ela          [GEN]
kitabı                 kitab+ı                        kök=kitap        [P3SG]
rafta                  raf+ta                         kök=raf          [LOC]
kaldı                  kal+dı                         kök=kal          [PAST]
```

```text
$ kokten segment "Gözlükçülerimizden biri, Ankara’ya 2024'te gelmeyebilirdi."
Göz·lük·çü·ler·imiz·den bir·i, Ankara·’·ya 2024·'·te gel·me·yebil·ir·di.
```

`--profile stable|causal|document` bağlam profilini seçer.

## Kodlama / çözme

```text
$ kokten encode --tokens "Evlerimizden geldik."
"Ev" "ler" "imiz" "den" " gel" "di" "k" "."

$ kokten encode "Evlerimizden geldik."          # kimlikler
$ kokten encode --offsets "Evlerimizden"         # kimlik, yüzey, bayt aralığı
$ kokten decode 1234 5678 91011
```

Seçenekler: `--vocab sozluk.json`, `--bos`, `--eos`, `--profile`.

## Biçim üretimi

```text
$ kokten generate kitap PL+P1SG+ABL
kitaplarımdan
$ kokten generate oku NEG+PROG+COP_PAST+AGR1PL_B
okumuyorduk
```

## Büyük dosyalar

```bash
# her satırı kodla, u32 (little-endian) kimlik akışı yaz
kokten tokenize-file derlem.txt derlem.bin [--gpu]

# derlemden sözlük eğit
kokten train-vocab derlem.txt --size 64000 --out sozluk.json

# derlemsiz (sözlükten) varsayılan sözlüğü yeniden üret
kokten build-vocab --out kokten-tr.json --merges 8000
```

## Ölçüm ve aygıt

```bash
kokten bench derlem.txt --gpu     # tek/çok çekirdek, GPU, kayıpsızlık denetimiyle
kokten gpu-info
kokten version
```

Sonraki: [Nasıl çalışır?](06-nasil-calisir.md)
