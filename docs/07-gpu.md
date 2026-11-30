# 7. GPU

## Ne yapar?

GPU yolu, sözcük çözümlemesini (aramanın en pahalı kısmı) NVIDIA GPU'da çalıştırır. Her GPU iş parçacığı bir **benzersiz** sözcüğü çözer; sonuçlar kodlayıcının paylaşılan önbelleğine yazılır, ardından kodlama önbellekten yapılır.

```text
metinler ─► benzersiz sözcükleri topla ─► GPU'da çöz ─► önbelleği doldur ─► kodla
```

## Doğruluk güvencesi

`kernel.cu`, CPU'daki `search::best` işlevinin birebir karşılığıdır: aynı tablolar, aynı deneme sırası, aynı budama ve eşitlikte ilk bulunanı seçme. Sınamalarda fark yoktur:

| Sınama | Sözcük | Fark |
|---|---|---|
| `tests/gpu_equivalence.rs` (gerçek sözcükler) | 28.113 | 0 |
| `examples/gpu_bench` (üretilmiş biçimler) | 954.627 | 0 |
| `kokten bench --gpu` (16.8 MB karışık derlem) | 99.723 satır | kimlikler birebir aynı |

## Gereksinim

- NVIDIA GPU, sm_75 (Turing) ve üstü
- NVIDIA sürücüsü (`nvcuda.dll` / `libcuda.so.1`)
- **CUDA araç takımı gerekmez**: çekirdek gömülü bir fatbin olarak gelir (sm_75, sm_80, sm_86, sm_89, sm_90 makine kodu + compute_75 PTX). Sürücü çalışma anında `libloading` ile açılır; GPU yoksa kütüphane CPU ile çalışmaya devam eder.

## Kullanım

```python
tok = kokten.Tokenizer()
if kokten.gpu_available():
    tok.enable_gpu(device=0)
    ids = tok.encode_batch_gpu(texts)
```

```bash
kokten gpu-info
kokten tokenize-file derlem.txt derlem.bin --gpu
kokten bench derlem.txt --gpu
```

## Hız (RTX 3070 Laptop, 954.627 benzersiz sözcük)

| Yol | Hız |
|---|---|
| CPU tek çekirdek | 0.21 M sözcük/s |
| CPU 16 çekirdek | 2.26 M sözcük/s |
| GPU (aktarım dahil) | **6.58 M sözcük/s** |

Uçtan uca kodlamada (toplama + önbellek doldurma dahil) bu makinede GPU yolu 16 çekirdekli CPU ile benzer hızdadır. Kazanç, benzersiz sözcük sayısı çok büyüdüğünde (derlem ön işleme, sözlük eğitimi) belirginleşir.

## Çekirdeği yeniden derlemek

Yalnız tablo düzeni değişirse gerekir:

```bash
cd crates/kokten/src/gpu
nvcc -fatbin -O3 -gencode arch=compute_75,code=[sm_75,compute_75] \
     -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 \
     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 \
     -o kernel.fatbin kernel.cu
```

Windows'ta `cl.exe` PATH'te değilse `-ccbin "<MSVC>/bin/Hostx64/x64"` ekleyin. Başka bir modül denemek için: `KOKTEN_CUDA_MODULE=yol/kernel.ptx`.
