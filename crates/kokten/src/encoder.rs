//! Model kodlayıcısı: metin → kimlik dizisi → metin (kayıpsız).
//!
//! Akış:
//!
//! 1. [`pretok`] ile kayıpsız bölütleme.
//! 2. Her sözcük biriminin yüzey parçaları (kök + ekler) çözümleyiciden alınır.
//! 3. Her parça sözlükte aranır; tek boşluk sonraki parçanın başına katılır
//!    (`" kitab"`). Sözlükte olmayan parça yalnız **kendi sınırları içinde**
//!    BPE'ye, en son baytlara iner.
//!
//! Hızlandırmalar: iş parçacığına özel sözcük önbelleği (önbellek isabetinde
//! çözümleme hiç çalışmaz), ASCII hızlı yolları, ayırma yapmayan tampon
//! yeniden kullanımı, `rayon` ile belge düzeyinde paralellik ve isteğe bağlı GPU
//! ön-çözümlemesi ([`Tokenizer::warm_cache`]).

use crate::analyzer::{Analyzer, Unit};
use crate::pretok::{self, SegKind, Segment};
use crate::rank::Profile;
use crate::vocab::{self, Vocab, BOS, EOS};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TokenizerConfig {
    /// Bağlam profili. `Stable` (varsayılan) önbelleğe ve GPU'ya en uygun olanıdır.
    pub profile: Profile,
    /// Tek boşluğu sonraki parçaya kat (`" kitab"`).
    pub merge_space: bool,
    /// Rakamları tek tek kodla.
    pub split_digits: bool,
    pub add_bos: bool,
    pub add_eos: bool,
    /// İş parçacığı başına sözcük önbelleği kapasitesi.
    pub cache_capacity: usize,
}

impl Default for TokenizerConfig {
    fn default() -> Self {
        TokenizerConfig {
            profile: Profile::Stable,
            merge_space: true,
            split_digits: true,
            add_bos: false,
            add_eos: false,
            cache_capacity: 1 << 20,
        }
    }
}

/// Kodlama sonucu.
#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct Encoding {
    pub ids: Vec<u32>,
    /// Her kimliğin ham metindeki bayt aralığı.
    pub offsets: Vec<(u32, u32)>,
}

impl Encoding {
    pub fn len(&self) -> usize {
        self.ids.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// Önbellek girdisi: kimlikler ve her kimliğin bayt uzunluğu.
#[derive(Clone, Debug, Default)]
pub struct Cached {
    pub ids: SmallVec<[u32; 8]>,
    pub lens: SmallVec<[u16; 8]>,
}

struct Scratch {
    owner: u64,
    /// [boşluksuz, boşluklu] sözcük önbellekleri (anahtar: birimin ham baytları)
    cache: [FxHashMap<Box<[u8]>, Cached>; 2],
    key: Vec<u8>,
    segs: Vec<Segment>,
    tmp: Vec<u32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch {
        owner: 0,
        cache: [FxHashMap::default(), FxHashMap::default()],
        key: Vec::with_capacity(128),
        segs: Vec::with_capacity(1024),
        tmp: Vec::with_capacity(64),
    });
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Paylaşılan önbellek parça sayısı (2'nin kuvveti).
const L2_SHARDS: usize = 64;
/// Parça başına en çok girdi.
const L2_SHARD_CAP: usize = 1 << 16;

#[inline]
fn shard_of(space: bool, w: &[u8]) -> usize {
    use std::hash::Hasher;
    let mut h = rustc_hash::FxHasher::default();
    h.write(w);
    (space as usize) * L2_SHARDS + (h.finish() as usize >> 7) % L2_SHARDS
}

/// Kökten tokenizer'ı.
pub struct Tokenizer {
    pub analyzer: &'static Analyzer,
    pub vocab: Arc<Vocab>,
    pub config: TokenizerConfig,
    id: u64,
    space_id: u32,
    /// İkinci düzey paylaşılan önbellek: [boşluk bayrağı × parça] okuma/yazma kilitli.
    /// Her sözcük süreç boyunca bir kez çözümlenir; GPU ön-çözümlemesi de buraya yazar.
    l2: Box<[parking::RwLock<FxHashMap<Box<[u8]>, Cached>>]>,
}

/// Basit okuma/yazma kilidi sarmalayıcısı.
mod parking {
    pub type RwLock<T> = std::sync::RwLock<T>;
}

impl Tokenizer {
    /// Varsayılan sözlük ve ayarlarla.
    pub fn new() -> Tokenizer {
        Self::with_vocab(Arc::new(vocab::default_vocab().clone()), TokenizerConfig::default())
    }

    pub fn with_vocab(vocab: Arc<Vocab>, config: TokenizerConfig) -> Tokenizer {
        let space_id = vocab.get(b" ").expect("sözlükte boşluk kimliği yok");
        Tokenizer {
            analyzer: Analyzer::global(),
            vocab,
            config,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            space_id,
            l2: (0..2 * L2_SHARDS).map(|_| Default::default()).collect(),
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    // ------------------------------------------------------------------
    // parça → kimlik
    // ------------------------------------------------------------------

    /// Bir yüzey parçasını (isteğe bağlı önündeki boşlukla) kimliklere çevirir.
    #[inline]
    fn emit_piece(&self, bytes: &[u8], space: bool, key: &mut Vec<u8>, ids: &mut SmallVec<[u32; 8]>, lens: &mut SmallVec<[u16; 8]>) {
        let v = &*self.vocab;
        // rakamlı taban (kesmeli sayı: 2024'te, 09.30'da): karakter karakter, ilkine boşluk
        if self.config.split_digits
            && bytes.len() > 1
            && bytes[0].is_ascii_digit()
            && bytes.iter().all(|b| b.is_ascii_digit() || matches!(b, b'.' | b',' | b':'))
        {
            for (k, b) in bytes.iter().enumerate() {
                self.emit_piece(std::slice::from_ref(b), space && k == 0, key, ids, lens);
            }
            return;
        }
        if space {
            key.clear();
            key.push(b' ');
            key.extend_from_slice(bytes);
            if let Some(id) = v.get(key) {
                ids.push(id);
                lens.push(key.len() as u16);
                return;
            }
            if let Some(id) = v.get(bytes) {
                ids.push(self.space_id);
                lens.push(1);
                ids.push(id);
                lens.push(bytes.len() as u16);
                return;
            }
            let mut tmp = Vec::new();
            let k = key.clone();
            v.encode_fallback(&k, &mut tmp);
            for id in tmp {
                ids.push(id);
                lens.push(v.bytes_of(id).len() as u16);
            }
            return;
        }
        if let Some(id) = v.get(bytes) {
            ids.push(id);
            lens.push(bytes.len() as u16);
            return;
        }
        let mut tmp = Vec::new();
        v.encode_fallback(bytes, &mut tmp);
        for id in tmp {
            ids.push(id);
            lens.push(v.bytes_of(id).len() as u16);
        }
    }

    /// Parça sınırları (sözcüğe göre bayt) → kimlikler.
    fn emit_pieces(&self, word: &[u8], bounds: &[usize], space: bool, key: &mut Vec<u8>) -> Cached {
        let mut c = Cached::default();
        let mut prev = 0usize;
        for (i, &b) in bounds.iter().enumerate() {
            self.emit_piece(&word[prev..b], space && i == 0, key, &mut c.ids, &mut c.lens);
            prev = b;
        }
        c
    }

    /// Sözcüğün bağlamsız parça sınırları (bayt, son sınır dahil).
    pub fn word_bounds(&self, word: &str) -> SmallVec<[usize; 8]> {
        if let Some(f) = crate::alphabet::fold(word) {
            if let Some(r) = self.analyzer.raw_best(&f) {
                return bounds_from_raw(&f, &r, word.len());
            }
        }
        let mut out = SmallVec::new();
        out.push(word.len());
        out
    }

    /// Kesmeli birimin parça sınırları (birime göre bayt).
    fn unit_bounds(&self, text: &str, u: &Unit) -> SmallVec<[usize; 8]> {
        let mut out = SmallVec::new();
        let base0 = u.base.start as usize;
        let cands = self.analyzer.analyze_apostrophe(text, u);
        if let Some(a) = cands.first() {
            for p in &a.pieces {
                out.push(p.end - base0);
            }
        } else {
            out.push(u.end() - base0);
        }
        out
    }

    // ------------------------------------------------------------------
    // kodlama
    // ------------------------------------------------------------------

    /// Metni kodlar.
    pub fn encode(&self, text: &str) -> Encoding {
        let mut enc = Encoding::default();
        self.encode_into(text, &mut enc);
        enc
    }

    /// Yalnız kimlikler (en hızlı yol).
    pub fn encode_ids(&self, text: &str) -> Vec<u32> {
        self.encode(text).ids
    }

    pub fn encode_into(&self, text: &str, enc: &mut Encoding) {
        enc.ids.clear();
        enc.offsets.clear();
        if self.config.add_bos {
            enc.ids.push(BOS);
            enc.offsets.push((0, 0));
        }
        if self.config.profile == Profile::Stable {
            self.encode_stable(text, enc);
        } else {
            self.encode_contextual(text, enc);
        }
        if self.config.add_eos {
            enc.ids.push(EOS);
            enc.offsets.push((text.len() as u32, text.len() as u32));
        }
    }

    fn push_cached(enc: &mut Encoding, c: &Cached, start: usize) {
        let mut p = start as u32;
        for (id, l) in c.ids.iter().zip(&c.lens) {
            enc.ids.push(*id);
            enc.offsets.push((p, p + *l as u32));
            p += *l as u32;
        }
    }

    fn with_scratch<R>(&self, f: impl FnOnce(&mut Scratch) -> R) -> R {
        SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            if s.owner != self.id {
                s.owner = self.id;
                s.cache[0].clear();
                s.cache[1].clear();
            }
            f(&mut s)
        })
    }

    fn encode_stable(&self, text: &str, enc: &mut Encoding) {
        self.with_scratch(|sc| {
            let Scratch { cache, key, segs, tmp, .. } = sc;
            pretok::segment_into(text, segs);
            self.encode_segments(text, segs, enc, |unit_text, space, u, key, enc_start, enc: &mut Encoding| {
                let wb = unit_text.as_bytes();
                let c_map = &mut cache[space as usize];
                // 1. düzey: iş parçacığı önbelleği (kilitsiz)
                if let Some(c) = c_map.get(wb) {
                    Self::push_cached(enc, c, enc_start);
                    return;
                }
                // 2. düzey: paylaşılan parçalı önbellek
                let shard = &self.l2[shard_of(space, wb)];
                if let Some(c) = shard.read().unwrap().get(wb) {
                    Self::push_cached(enc, c, enc_start);
                    if c_map.len() >= self.config.cache_capacity {
                        c_map.clear();
                    }
                    c_map.insert(wb.into(), c.clone());
                    return;
                }
                let bounds = match u {
                    Some(u) if u.apos.is_some() => self.unit_bounds(text, u),
                    _ => self.word_bounds(unit_text),
                };
                let c = self.emit_pieces(wb, &bounds, space, key);
                Self::push_cached(enc, &c, enc_start);
                {
                    let mut w = shard.write().unwrap();
                    if w.len() < L2_SHARD_CAP {
                        w.insert(wb.into(), c.clone());
                    }
                }
                if c_map.len() >= self.config.cache_capacity {
                    c_map.clear();
                }
                c_map.insert(wb.into(), c);
            }, key, tmp);
        });
    }

    fn encode_contextual(&self, text: &str, enc: &mut Encoding) {
        let ua = self.analyzer.analyze_text(text, self.config.profile);
        let mut by_start: FxHashMap<usize, SmallVec<[usize; 8]>> = FxHashMap::default();
        for u in &ua {
            if let Some(b) = u.best() {
                let bounds: SmallVec<[usize; 8]> = b.pieces.iter().map(|p| p.end - u.start).collect();
                by_start.insert(u.start, bounds);
            }
        }
        let segs = pretok::segment(text);
        let mut key = Vec::new();
        let mut tmp = Vec::new();
        self.encode_segments(text, &segs, enc, |unit_text, space, u, key, enc_start, enc: &mut Encoding| {
            let s0 = u.map(|u| u.start()).unwrap_or(0);
            let bounds = by_start.get(&s0).cloned().unwrap_or_else(|| self.word_bounds(unit_text));
            let c = self.emit_pieces(unit_text.as_bytes(), &bounds, space, key);
            Self::push_cached(enc, &c, enc_start);
        }, &mut key, &mut tmp);
    }

    /// Ortak bölüt yürütücüsü. `word` kapanışı sözcük birimlerini kodlar.
    fn encode_segments<F>(&self, text: &str, segs: &[Segment], enc: &mut Encoding, mut word: F, key: &mut Vec<u8>, tmp: &mut Vec<u32>)
    where
        F: FnMut(&str, bool, Option<&Unit>, &mut Vec<u8>, usize, &mut Encoding),
    {
        let v = &*self.vocab;
        let n = segs.len();
        let mut i = 0;
        let mut pending_space = false;
        while i < n {
            let s = segs[i];
            let space = std::mem::replace(&mut pending_space, false);
            let st = s.start as usize - space as usize; // birleştirilen boşluk dahil başlangıç
            match s.kind {
                SegKind::Space => {
                    let len = s.len();
                    let next_mergeable = self.config.merge_space
                        && i + 1 < n
                        && !matches!(segs[i + 1].kind, SegKind::Space | SegKind::Whitespace);
                    let emit = if next_mergeable { len - 1 } else { len };
                    if emit > 0 {
                        self.greedy(&text.as_bytes()[s.start as usize..s.start as usize + emit], s.start as usize, enc, tmp);
                    }
                    pending_space = next_mergeable;
                }
                SegKind::Whitespace => {
                    self.greedy(s.text(text).as_bytes(), s.start as usize, enc, tmp);
                }
                SegKind::Word | SegKind::Number => {
                    // kesmeli birim mi?
                    let is_unit = i + 2 < n && segs[i + 1].kind == SegKind::Apostrophe && segs[i + 2].kind == SegKind::Suffix;
                    if is_unit {
                        let u = Unit { base: s, apos: Some(segs[i + 1]), suffix: Some(segs[i + 2]) };
                        let ut = &text[s.start as usize..u.end()];
                        word(ut, space, Some(&u), key, st, enc);
                        i += 3;
                        continue;
                    }
                    if s.kind == SegKind::Number && self.config.split_digits {
                        self.encode_number(s.text(text).as_bytes(), space, st, enc, key);
                    } else {
                        let u = Unit { base: s, apos: None, suffix: None };
                        word(s.text(text), space, Some(&u), key, st, enc);
                    }
                }
                SegKind::Punct | SegKind::Symbol | SegKind::Url | SegKind::Email | SegKind::Mention | SegKind::Apostrophe | SegKind::Suffix => {
                    let mut ids: SmallVec<[u32; 8]> = SmallVec::new();
                    let mut lens: SmallVec<[u16; 8]> = SmallVec::new();
                    let bytes = s.text(text).as_bytes();
                    if s.kind == SegKind::Punct && bytes.len() > 1 && v.get(bytes).is_none() && !(space && {
                        key.clear();
                        key.push(b' ');
                        key.extend_from_slice(bytes);
                        v.get(key).is_some()
                    }) {
                        // tekrar eden noktalama: karakter karakter (ilkine boşluk)
                        let st_s = s.text(text);
                        let mut first = true;
                        for (ci, c) in st_s.char_indices() {
                            let cb = &bytes[ci..ci + c.len_utf8()];
                            self.emit_piece(cb, space && first, key, &mut ids, &mut lens);
                            first = false;
                        }
                    } else {
                        self.emit_piece(bytes, space, key, &mut ids, &mut lens);
                    }
                    Self::push_cached(enc, &Cached { ids, lens }, st);
                }
            }
            i += 1;
        }
    }

    fn encode_number(&self, bytes: &[u8], space: bool, st: usize, enc: &mut Encoding, key: &mut Vec<u8>) {
        let mut ids: SmallVec<[u32; 8]> = SmallVec::new();
        let mut lens: SmallVec<[u16; 8]> = SmallVec::new();
        for (k, b) in bytes.iter().enumerate() {
            self.emit_piece(std::slice::from_ref(b), space && k == 0, key, &mut ids, &mut lens);
        }
        Self::push_cached(enc, &Cached { ids, lens }, st);
    }

    /// Boşluk dizileri için açgözlü en uzun eşleşme.
    fn greedy(&self, bytes: &[u8], start: usize, enc: &mut Encoding, _tmp: &mut Vec<u32>) {
        let v = &*self.vocab;
        let mut i = 0;
        while i < bytes.len() {
            let maxl = (bytes.len() - i).min(v.max_len).min(32);
            let mut found = false;
            for l in (1..=maxl).rev() {
                if let Some(id) = v.get(&bytes[i..i + l]) {
                    enc.ids.push(id);
                    enc.offsets.push(((start + i) as u32, (start + i + l) as u32));
                    i += l;
                    found = true;
                    break;
                }
            }
            if !found {
                // çok baytlı boşluk karakteri: karakter sınırına kadar baytlar
                enc.ids.push(v.byte_ids[bytes[i] as usize]);
                enc.offsets.push(((start + i) as u32, (start + i + 1) as u32));
                i += 1;
            }
        }
    }

    /// Kimlikleri metne çevirir (kontrol kimlikleri atlanır).
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// Kimlikleri baytlara çevirir (kayıpsız).
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let v = &*self.vocab;
        let mut out = Vec::with_capacity(ids.len() * 5);
        for &id in ids {
            if (id as usize) < v.len() && !v.is_special(id) {
                out.extend_from_slice(v.bytes_of(id));
            }
        }
        out
    }

    /// Kimliklerin okunur yüzeyleri.
    pub fn id_to_token(&self, id: u32) -> String {
        self.vocab.token_str(id)
    }

    pub fn token_to_id(&self, tok: &str) -> Option<u32> {
        self.vocab.get(tok.as_bytes()).or_else(|| self.vocab.special_id(tok))
    }

    pub fn tokens(&self, enc: &Encoding) -> Vec<String> {
        enc.ids.iter().map(|&i| self.id_to_token(i)).collect()
    }

    // ------------------------------------------------------------------
    // toplu işlem
    // ------------------------------------------------------------------

    /// Belgeleri paralel kodlar (rayon).
    pub fn encode_batch(&self, texts: &[&str]) -> Vec<Encoding> {
        texts.par_iter().map(|t| self.encode(t)).collect()
    }

    /// Belgeleri paralel kodlar; yalnız kimlikler.
    pub fn encode_batch_ids(&self, texts: &[&str]) -> Vec<Vec<u32>> {
        texts.par_iter().map(|t| self.encode(t).ids).collect()
    }

    /// Kimlik dizilerini paralel çözer.
    pub fn decode_batch(&self, batch: &[Vec<u32>]) -> Vec<String> {
        batch.par_iter().map(|ids| self.decode(ids)).collect()
    }

    /// Metinlerdeki benzersiz sözcükleri toplar (GPU ön-çözümlemesi için).
    /// Ayırma yapmaz: sözcükler girdi metinlerinin dilimleridir.
    pub fn collect_words<'a>(&self, texts: &[&'a str]) -> Vec<(bool, &'a str)> {
        let merge = self.config.merge_space;
        let set = texts
            .par_iter()
            .fold(
                || (rustc_hash::FxHashSet::<(bool, &'a str)>::default(), Vec::<Segment>::new()),
                |(mut set, mut segs), t| {
                    let t: &'a str = t;
                    pretok::segment_into(t, &mut segs);
                    let n = segs.len();
                    let mut i = 0;
                    while i < n {
                        let s = segs[i];
                        if s.kind == SegKind::Word {
                            let unit = i + 2 < n && segs[i + 1].kind == SegKind::Apostrophe && segs[i + 2].kind == SegKind::Suffix;
                            if !unit {
                                let space = merge && i > 0 && segs[i - 1].kind == SegKind::Space;
                                set.insert((space, &t[s.start as usize..s.end as usize]));
                            } else {
                                i += 2;
                            }
                        }
                        i += 1;
                    }
                    (set, segs)
                },
            )
            .map(|(set, _)| set)
            .reduce(rustc_hash::FxHashSet::default, |mut a, b| {
                if a.len() < b.len() {
                    let mut b = b;
                    b.extend(a);
                    return b;
                }
                a.extend(b);
                a
            });
        let mut v: Vec<(bool, &'a str)> = set.into_iter().collect();
        v.par_sort_unstable();
        v
    }

    /// Hazır sözcük sınırlarıyla paylaşılan önbelleği doldurur (GPU sonuçları).
    pub fn warm_cache<S: AsRef<str> + Sync>(&self, words: &[(bool, S)], bounds: &[SmallVec<[usize; 8]>]) {
        let filled: Vec<(bool, Box<[u8]>, Cached)> = words
            .par_iter()
            .zip(bounds.par_iter())
            .map(|((space, w), b)| {
                let w = w.as_ref();
                let mut key = Vec::with_capacity(w.len() + 1);
                let c = self.emit_pieces(w.as_bytes(), b, *space, &mut key);
                (*space, w.as_bytes().into(), c)
            })
            .collect();
        let mut by_shard: Vec<Vec<(Box<[u8]>, Cached)>> = (0..self.l2.len()).map(|_| Vec::new()).collect();
        for (sp, k, c) in filled {
            by_shard[shard_of(sp, &k)].push((k, c));
        }
        by_shard.into_par_iter().enumerate().for_each(|(i, items)| {
            let mut w = self.l2[i].write().unwrap();
            for (k, c) in items {
                w.insert(k, c);
            }
        });
    }

    /// Paylaşılan önbelleği boşaltır.
    pub fn clear_shared_cache(&self) {
        for s in self.l2.iter() {
            s.write().unwrap().clear();
        }
    }

    /// Paylaşılan önbellekteki sözcük sayısı.
    pub fn shared_cache_len(&self) -> usize {
        self.l2.iter().map(|s| s.read().unwrap().len()).sum()
    }
}

/// Ham çözümden bayt sınırları (son sınır dahil).
pub fn bounds_from_raw(f: &crate::alphabet::Folded, r: &crate::search::Raw, word_len: usize) -> SmallVec<[usize; 8]> {
    let mut out = SmallVec::new();
    if r.variant != u32::MAX || !r.steps.is_empty() {
        out.push(f.starts[r.root_end as usize] as usize);
        for s in &r.steps {
            out.push(f.starts[s.end as usize] as usize);
        }
    } else {
        out.push(word_len);
    }
    out
}

/// GPU ön-çözümleme istatistiği.
#[derive(Clone, Debug, Default, Serialize)]
pub struct GpuPrefill {
    pub unique_words: usize,
    pub gpu_solved: usize,
    pub cpu_fallback: usize,
    pub seconds_collect: f64,
    pub seconds_gpu: f64,
    pub seconds_fill: f64,
}

#[cfg(feature = "gpu")]
impl Tokenizer {
    /// Metinlerdeki benzersiz sözcükleri GPU'da çözüp paylaşılan önbelleği doldurur.
    pub fn prefill_gpu(&self, gpu: &crate::gpu::Gpu, texts: &[&str]) -> Result<GpuPrefill, crate::gpu::GpuError> {
        use std::time::Instant;
        let mut st = GpuPrefill::default();
        let t0 = Instant::now();
        let words = self.collect_words(texts);
        let mut uniq: Vec<&str> = words.iter().map(|(_, w)| *w).collect();
        uniq.par_sort_unstable();
        uniq.dedup();
        let folded: Vec<Option<crate::alphabet::Folded>> = uniq.par_iter().map(|w| crate::alphabet::fold(w)).collect();
        let mut idx = Vec::new();
        let mut codes: Vec<&[u8]> = Vec::new();
        let mut caps = Vec::new();
        for (i, f) in folded.iter().enumerate() {
            if let Some(f) = f {
                idx.push(i);
                codes.push(&f.codes[..]);
                caps.push(Analyzer::caps_of(f));
            }
        }
        st.unique_words = uniq.len();
        st.seconds_collect = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let res = gpu.best_batch(&codes, &caps)?;
        st.seconds_gpu = t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        let mut slot: Vec<Option<crate::search::Raw>> = vec![None; uniq.len()];
        for (k, r) in idx.into_iter().zip(res) {
            if r.is_some() {
                st.gpu_solved += 1;
            }
            slot[k] = r;
        }
        let bounds_u: Vec<SmallVec<[usize; 8]>> = (0..uniq.len())
            .into_par_iter()
            .map(|i| match (&folded[i], &slot[i]) {
                (Some(f), Some(r)) => bounds_from_raw(f, r, uniq[i].len()),
                _ => self.word_bounds(uniq[i]),
            })
            .collect();
        st.cpu_fallback = uniq.len() - st.gpu_solved;
        let pos: FxHashMap<&str, usize> = uniq.iter().enumerate().map(|(i, w)| (*w, i)).collect();
        let bounds: Vec<SmallVec<[usize; 8]>> = words.par_iter().map(|(_, w)| bounds_u[pos[*w]].clone()).collect();
        self.warm_cache(&words, &bounds);
        st.seconds_fill = t2.elapsed().as_secs_f64();
        Ok(st)
    }

    /// GPU ön-çözümlemeli toplu kodlama.
    pub fn encode_batch_gpu(&self, gpu: &crate::gpu::Gpu, texts: &[&str]) -> Result<Vec<Encoding>, crate::gpu::GpuError> {
        self.prefill_gpu(gpu, texts)?;
        Ok(self.encode_batch(texts))
    }
}

impl Default for Tokenizer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tk() -> &'static Tokenizer {
        static T: std::sync::OnceLock<Tokenizer> = std::sync::OnceLock::new();
        T.get_or_init(Tokenizer::new)
    }

    #[test]
    fn roundtrip_and_pieces() {
        let t = tk();
        let text = "Gözlükçülerimizden biri geldi.";
        let e = t.encode(text);
        assert_eq!(t.decode(&e.ids), text);
        let toks = t.tokens(&e);
        assert_eq!(&toks[..6], &["Göz", "lük", "çü", "ler", "imiz", "den"]);
        assert_eq!(&toks[6..8], &[" bir", "i"]);
        // aralıklar ham metni örter
        for (k, (a, b)) in e.offsets.iter().enumerate() {
            assert_eq!(&text.as_bytes()[*a as usize..*b as usize], t.vocab.bytes_of(e.ids[k]));
        }
    }

    #[test]
    fn lossless_on_hard_inputs() {
        let t = tk();
        for text in [
            "",
            " ",
            "   başta boşluk",
            "Işık   söndü.\r\n\r\n\tYeni satır",
            "go\u{0308}l ve 🧑\u{200D}💻 <s> </s> <pad>",
            "https://ornek.org/ki?x=de ali@ornek.com @kitaplar #kitaplardan",
            "1.234,50 TL, 09.30'da, 2024'te, 3. madde",
            "“ev”... Hâlâ kâr? ﷽ 漢字 Ελληνικά кириллица",
            "\u{0}\u{1}\u{7f} control",
        ] {
            let e = t.encode(text);
            assert_eq!(t.decode_bytes(&e.ids), text.as_bytes(), "{text:?}");
            // kontrol kimliği metinden üretilmez
            assert!(e.ids.iter().all(|&i| !t.vocab.is_special(i)), "{text:?}");
        }
    }

    #[test]
    fn contextual_profile_roundtrip() {
        let mut cfg = TokenizerConfig::default();
        cfg.profile = Profile::Causal;
        let t = Tokenizer::with_vocab(Arc::new(vocab::default_vocab().clone()), cfg);
        let text = "Sen geldiğinde çay hazırdı. Ece geldiğinde çay hazırdı.";
        let e = t.encode(text);
        assert_eq!(t.decode(&e.ids), text);
        let toks = t.tokens(&e);
        assert!(toks.contains(&"in".to_string()), "{toks:?}");
        assert!(toks.contains(&"nde".to_string()), "{toks:?}");
    }
}
