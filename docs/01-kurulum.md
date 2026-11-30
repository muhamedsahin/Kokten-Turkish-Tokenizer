# 1. Kurulum

Kökten üç biçimde kullanılır: **Python paketi**, **Rust kütüphanesi** ve **`kokten` komut satırı aracı**. Hepsi aynı Rust çekirdeğini kullanır ve paket yöneticileriyle kurulur.

| Ne için | Komut | Paket sayfası |
|---|---|---|
| Python kütüphanesi | `pip install kokten` | [pypi.org/project/kokten](https://pypi.org/project/kokten/) |
| Rust kütüphanesi | `cargo add kokten` | [crates.io/crates/kokten](https://crates.io/crates/kokten) · [docs.rs/kokten](https://docs.rs/kokten) |
| Komut satırı aracı | `cargo install kokten-cli` | [crates.io/crates/kokten-cli](https://crates.io/crates/kokten-cli) |

## Python

```bash
pip install kokten
pip install "kokten[numpy]"     # NumPy yardımcıları (encode_batch_numpy, pad_batch) için
```

```python
import kokten
print(kokten.Analyzer().best("Gözlükçülerimizden")["segmentation"])
# Göz+lük+çü+ler+imiz+den
```

- **Windows (x64)**: hazır wheel indirilir, derleme gerekmez. Python 3.9 ve üstünün tümünde çalışır (abi3).
- **Linux ve macOS**: `pip` kaynak paketi indirip derler. Bunun için [Rust](https://rustup.rs) kurulu olmalıdır (`curl https://sh.rustup.rs -sSf | sh`). Derleme birkaç dakika sürer.
- **GPU**: aynı paketin içindedir. NVIDIA sürücüsü varsa `kokten.gpu_available()` `True` döner; CUDA araç takımı gerekmez.

Sanal ortamda kurmak önerilir:

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install kokten
```

## Rust

```bash
cargo add kokten
cargo add kokten --no-default-features     # GPU desteği olmadan
```

ya da `Cargo.toml` içinde:

```toml
[dependencies]
kokten = "0.1"
```

API belgesi: [docs.rs/kokten](https://docs.rs/kokten).

## Komut satırı aracı

```bash
cargo install kokten-cli
kokten analyze Gözlükçülerimizden
```

## Gereksinimler

| Bileşen | Sürüm | Not |
|---|---|---|
| Python | 3.9+ | Python paketi için |
| Rust | 1.80+ | Rust kütüphanesi, komut satırı aracı ve Linux/macOS'ta pip kurulumu için |
| NVIDIA sürücüsü | CUDA 12/13 sürücüsü | **İsteğe bağlı**, yalnız GPU yolu için. CUDA araç takımı (nvcc) **gerekmez**. |

## Kaynaktan derleme (geliştirme)

```bash
git clone https://github.com/muhamedsahin/Turkish-Tokenizer.git
cd Turkish-Tokenizer

pip install maturin numpy
cd crates/kokten-py
maturin develop --release        # düzenlenebilir geliştirme kurulumu
maturin build --release          # dağıtılabilir wheel: ../../target/wheels/
cd ../..

cargo build --release -p kokten-cli     # ./target/release/kokten
```

## Kurulumu sınama

```bash
python -c "import kokten; t=kokten.Tokenizer(); print(t.tokenize('Evlerimizden geldik.'))"
kokten gpu-info        # GPU varsa aygıt bilgisini yazar
```

Kaynak klasöründe tüm sınamalar:

```bash
cargo test --release --workspace --exclude kokten-py
pip install pytest && pytest tests_py
```

Sonraki: [Python ile kullanım](02-python.md)
