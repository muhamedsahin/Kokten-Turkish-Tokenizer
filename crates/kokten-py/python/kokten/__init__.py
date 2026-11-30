"""Kökten — Türkçe için kök ve ek farkındalıklı, kayıpsız, GPU destekli tokenizer.

Hızlı başlangıç::

    import kokten

    an = kokten.Analyzer()
    an.best("Gözlükçülerimizden")["segmentation"]   # 'Göz+lük+çü+ler+imiz+den'

    tok = kokten.Tokenizer()
    enc = tok.encode("Evlerimizden geldik.")
    enc.tokens                                      # ['Ev', 'ler', 'imiz', 'den', ' gel', 'di', 'k', '.']
    tok.decode(enc.ids)                              # 'Evlerimizden geldik.'

Çekirdek Rust ile yazılmıştır; toplu işlemler GIL'i bırakır ve tüm
çekirdekleri kullanır. NVIDIA GPU varsa ``tok.enable_gpu()`` ile benzersiz
sözcükler GPU'da çözülür (sonuç CPU ile birebir aynıdır).
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

from ._kokten import Analyzer, Encoding, Tokenizer, __version__, gpu_available, train_vocab

__all__ = [
    "Analyzer",
    "Encoding",
    "Tokenizer",
    "__version__",
    "gpu_available",
    "train_vocab",
    "encode_batch_numpy",
    "pad_batch",
    "analyze",
    "segment",
    "generate",
]

_default_analyzer: Optional[Analyzer] = None


def _an() -> Analyzer:
    global _default_analyzer
    if _default_analyzer is None:
        _default_analyzer = Analyzer()
    return _default_analyzer


def analyze(word: str) -> list:
    """Bir sözcüğün bağlamsız çözüm adayları."""
    return _an().analyze(word)


def segment(text: str, profile: str = "document") -> List[str]:
    """Metnin yüzey parçaları (birleşimi metnin kendisidir)."""
    return [p["text"] for p in _an().segment(text, profile)]


def generate(lemma: str, morphs: Sequence[str] | str) -> List[str]:
    """Biçim üretimi: ``generate("kitap", "PL+P1SG+ABL")`` → ``['kitaplarımdan']``."""
    if isinstance(morphs, str):
        morphs = morphs.split("+")
    return _an().generate(lemma, list(morphs))


def encode_batch_numpy(tok: Tokenizer, texts: Sequence[str]):
    """Toplu kodlama; NumPy düz dizi ve satır sınırları döndürür.

    Dönüş: ``(ids: np.ndarray[uint32], row_splits: np.ndarray[int64])``;
    ``i``. belgenin kimlikleri ``ids[row_splits[i]:row_splits[i+1]]``.
    """
    import numpy as np

    raw, offs = tok.encode_batch_flat(list(texts))
    return np.frombuffer(raw, dtype="<u4"), np.asarray(offs, dtype=np.int64)


def pad_batch(
    tok: Tokenizer,
    texts: Sequence[str],
    max_length: Optional[int] = None,
    pad_id: int = 0,
    dtype: str = "int64",
    truncation: bool = True,
):
    """Dolgulu ``(input_ids, attention_mask)`` NumPy dizileri (sağdan dolgu)."""
    import numpy as np

    flat, splits = encode_batch_numpy(tok, texts)
    lengths = np.diff(splits)
    width = int(lengths.max()) if len(lengths) else 0
    if max_length is not None:
        width = min(width, max_length) if truncation else max(width, max_length)
    ids = np.full((len(texts), width), pad_id, dtype=dtype)
    mask = np.zeros((len(texts), width), dtype=dtype)
    for i in range(len(texts)):
        row = flat[splits[i] : splits[i + 1]][:width]
        ids[i, : len(row)] = row
        mask[i, : len(row)] = 1
    return ids, mask
