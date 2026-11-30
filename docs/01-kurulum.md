# 1. Kurulum

Kökten üç biçimde kullanılır: **Python paketi**, **Rust kütüphanesi** ve **`kokten` komut satırı aracı**. Hepsi aynı Rust çekirdeğini kullanır.

## Gereksinimler

| Bileşen | Sürüm | Not |
|---|---|---|
| Rust | 1.80+ (`rustup` ile) | Derleme için zorunlu |
| Python | 3.9+ | Yalnız Python paketi için |
| maturin | 1.7+ | Python uzantısını derler |
| NVIDIA sürücüsü | CUDA 12/13 sürücüsü | **İsteğe bağlı**, yalnız GPU yolu için. CUDA araç takımı (nvcc) **gerekmez**. |

## Python paketi

```bash
git clone https://github.com/muhamedsahin/Turkish-Tokenizer.git
cd Turkish-Tokenizer

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install maturin numpy
cd crates/kokten-py
maturin develop --release        # geliştirme kurulumu
cd ../..
python -c "import kokten; print(kokten.Analyzer().best('Gözlükçülerimizden')['segmentation'])"
# Göz+lük+çü+ler+imiz+den
```

Dağıtılabilir tekerlek (wheel) için:

```bash
cd crates/kokten-py
maturin build --release
pip install ../../target/wheels/kokten-*.whl
```

Tekerlek `abi3` olarak derlenir: tek dosya Python 3.9 ve üstünün tümünde çalışır.

## Komut satırı aracı

```bash
cargo build --release -p kokten-cli
./target/release/kokten analyze Gözlükçülerimizden
```

Sistem geneline kurmak için: `cargo install --path crates/kokten-cli`.

## Rust kütüphanesi

```toml
[dependencies]
kokten = { git = "https://github.com/muhamedsahin/Turkish-Tokenizer.git" }
# GPU desteği olmadan:
# kokten = { git = "...", default-features = false }
```

## Kurulumu sınama

```bash
cargo test --release --workspace --exclude kokten-py
pip install pytest && pytest tests_py
kokten gpu-info        # GPU varsa aygıt bilgisini yazar
```

Sonraki: [Python ile kullanım](02-python.md)
