"""Kökten Python bağlaması sınamaları: pytest tests_py"""

import os
import random

import pytest

import kokten

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(HERE, "..", "plan")


@pytest.fixture(scope="module")
def tok():
    return kokten.Tokenizer()


@pytest.fixture(scope="module")
def an():
    return kokten.Analyzer()


def test_plan_example(an):
    a = an.best("Gözlükçülerimizden")
    assert a["segmentation"] == "Göz+lük+çü+ler+imiz+den"
    assert a["root"] == "göz"
    assert a["lemma"] == "gözlükçü"
    assert a["morphs"] == ["NESS", "AGENT_CI", "PL", "P1PL", "ABL"]
    # bayt aralıkları ham yazıya denk
    word = "Gözlükçülerimizden"
    for p in a["pieces"]:
        assert word.encode()[p["start"] : p["end"]].decode() == p["text"]


def test_context_profiles(an):
    sen = an.analyze_text("Sen geldiğinde çay hazırdı.", "document")[1]["best"]
    ece = an.analyze_text("Ece geldiğinde çay hazırdı.", "document")[1]["best"]
    assert sen["segmentation"] == "gel+diğ+in+de"
    assert ece["segmentation"] == "gel+diğ+i+nde"


def test_generate(an):
    assert an.generate("kitap", ["PL", "P1SG", "ABL"]) == ["kitaplarımdan"]
    assert kokten.generate("burun", "P1SG") == ["burnum"]
    assert kokten.generate("git", "FUT+AGR1SG_A") == ["gideceğim"]


def test_roundtrip_basic(tok):
    text = "Evlerimizden çıktık; Ankara’ya 2024'te gittik! 🧑‍💻 https://ornek.org/ki?x=de"
    enc = tok.encode(text)
    assert tok.decode(enc.ids) == text
    # her kimliğin aralığı, kimliğin bayt yüzeyine eşittir
    raw = text.encode()
    for (a, b), i in zip(enc.offsets, enc.ids):
        assert raw[a:b] == tok.decode_bytes([i])


def test_roundtrip_random_unicode(tok):
    rng = random.Random(1234)
    alphabet = "abcçdefgğhıijklmnoöprsştuüvyzABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZ0123456789 .,;:!?'’\"“”()\n\t-—…âîû" + "é漢字🙂̈̇‍"
    for _ in range(300):
        n = rng.randint(0, 60)
        s = "".join(rng.choice(alphabet) for _ in range(n))
        ids = tok.encode_ids(s)
        assert tok.decode_bytes(ids) == s.encode("utf-8")


def test_special_tokens_never_from_text(tok):
    ids = tok.encode_ids("<s> </s> <pad> <|endoftext|>")
    specials = {i for _, i in tok.special_tokens()}
    assert not (set(ids) & specials)


def test_batch_matches_single(tok):
    texts = ["Kitabı rafa koydum.", "Ela’nın kitabı rafta kaldı.", "", "çok   boşluk"]
    batch = tok.encode_batch(texts)
    assert batch == [tok.encode_ids(t) for t in texts]
    assert tok.decode_batch(batch) == texts


def test_numpy_helpers(tok):
    np = pytest.importorskip("numpy")
    texts = ["Evlerimizden geldik.", "Kitaplarımızı aldık, sonra gittik."]
    flat, splits = kokten.encode_batch_numpy(tok, texts)
    assert flat.dtype == np.uint32
    for i, t in enumerate(texts):
        assert flat[splits[i] : splits[i + 1]].tolist() == tok.encode_ids(t)
    ids, mask = kokten.pad_batch(tok, texts, pad_id=0)
    assert ids.shape == mask.shape
    assert int(mask[0].sum()) == len(tok.encode_ids(texts[0]))


def test_paradigms_from_plan(an):
    path = os.path.join(PLAN, "veri", "ad_paradigmalari.txt")
    if not os.path.exists(path):
        pytest.skip("plan verisi yok")
    lines = open(path, encoding="utf-8").read().splitlines()
    header = lines[0].split("\t")
    total = found = 0
    for line in lines[1:]:
        cols = line.split("\t")
        base = cols[0]
        for j, cell in enumerate(cols[1:], start=1):
            total += 1
            if any(c["root"].lower() == base and c["morphs"] == [header[j]] for c in an.analyze(cell)):
                found += 1
    assert found == total


@pytest.mark.skipif(not kokten.gpu_available(), reason="CUDA aygıtı yok")
def test_gpu_equals_cpu():
    t = kokten.Tokenizer()
    info = t.enable_gpu()
    assert "sm_" in info
    texts = ["Gözlükçülerimizden biri geldi.", "Kitaplarımızı aldık.", "lunatekten 3'te çıkmıyor"] * 50
    gpu = t.encode_batch_gpu(texts)
    cpu = kokten.Tokenizer().encode_batch(texts)
    assert gpu == cpu
