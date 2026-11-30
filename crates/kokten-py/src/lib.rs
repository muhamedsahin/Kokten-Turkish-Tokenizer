//! Python bağlaması (`kokten._kokten`).
//!
//! Ağır işlerde (toplu kodlama, GPU, eğitim) GIL bırakılır; rayon iş parçacıkları
//! Python iş parçacıklarından bağımsız çalışır.

use kokten::{Analysis, Analyzer, Profile, Tokenizer, TokenizerConfig, Vocab};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::sync::Arc;

fn profile(s: &str) -> PyResult<Profile> {
    Profile::parse(s).ok_or_else(|| PyValueError::new_err(format!("bilinmeyen profil: {s} (stable|causal|document)")))
}

fn analysis_dict<'py>(py: Python<'py>, a: &Analysis) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("word", &a.word)?;
    d.set_item("root", &a.root)?;
    d.set_item("root_pos", a.root_pos)?;
    d.set_item("lemma", &a.lemma)?;
    d.set_item("upos", a.upos)?;
    d.set_item("morphs", a.morphs.clone())?;
    d.set_item("segmentation", a.segmentation())?;
    let pieces = PyList::empty(py);
    for p in &a.pieces {
        let pd = PyDict::new(py);
        pd.set_item("text", &p.text)?;
        pd.set_item("start", p.start)?;
        pd.set_item("end", p.end)?;
        pd.set_item("kind", format!("{:?}", p.kind).to_lowercase())?;
        pd.set_item("morph", p.morph)?;
        pieces.append(pd)?;
    }
    d.set_item("pieces", pieces)?;
    d.set_item("cost", a.cost)?;
    d.set_item("prob", a.prob)?;
    d.set_item("guessed", a.guessed)?;
    d.set_item("nonstandard", a.nonstandard)?;
    d.set_item("source", &a.source)?;
    Ok(d)
}

/// Biçimbilimsel çözümleyici.
#[pyclass(name = "Analyzer", module = "kokten._kokten")]
struct PyAnalyzer {}

#[pymethods]
impl PyAnalyzer {
    #[new]
    fn new(py: Python<'_>) -> Self {
        py.detach(Analyzer::global);
        PyAnalyzer {}
    }

    /// Bir sözcüğün bağlamsız adayları (olasılık sırasıyla).
    fn analyze<'py>(&self, py: Python<'py>, word: &str) -> PyResult<Bound<'py, PyList>> {
        let v = Analyzer::global().analyze(word);
        let l = PyList::empty(py);
        for a in &v {
            l.append(analysis_dict(py, a)?)?;
        }
        Ok(l)
    }

    /// En olası bağlamsız çözüm.
    fn best<'py>(&self, py: Python<'py>, word: &str) -> PyResult<Bound<'py, PyDict>> {
        analysis_dict(py, &Analyzer::global().best(word))
    }

    /// Metni bağlamla çözümler.
    #[pyo3(signature = (text, profile="document"))]
    fn analyze_text<'py>(&self, py: Python<'py>, text: &str, profile: &str) -> PyResult<Bound<'py, PyList>> {
        let p = self::profile(profile)?;
        let ua = py.detach(|| Analyzer::global().analyze_text(text, p));
        let l = PyList::empty(py);
        for u in &ua {
            let d = PyDict::new(py);
            d.set_item("text", &u.text)?;
            d.set_item("start", u.start)?;
            d.set_item("end", u.end)?;
            d.set_item("chosen", u.chosen)?;
            let c = PyList::empty(py);
            for a in &u.candidates {
                c.append(analysis_dict(py, a)?)?;
            }
            d.set_item("candidates", c)?;
            match u.best() {
                Some(b) => d.set_item("best", analysis_dict(py, b)?)?,
                None => d.set_item("best", py.None())?,
            }
            l.append(d)?;
        }
        Ok(l)
    }

    /// Metnin yüzey parçaları (birleşimi metnin kendisi).
    #[pyo3(signature = (text, profile="document"))]
    fn segment<'py>(&self, py: Python<'py>, text: &str, profile: &str) -> PyResult<Bound<'py, PyList>> {
        let p = self::profile(profile)?;
        let pieces = py.detach(|| Analyzer::global().segment_text(text, p));
        let l = PyList::empty(py);
        for pc in &pieces {
            let pd = PyDict::new(py);
            pd.set_item("text", &pc.text)?;
            pd.set_item("start", pc.start)?;
            pd.set_item("end", pc.end)?;
            pd.set_item("kind", format!("{:?}", pc.kind).to_lowercase())?;
            pd.set_item("morph", pc.morph)?;
            l.append(pd)?;
        }
        Ok(l)
    }

    /// Biçim üretimi: generate("kitap", ["PL", "P1SG", "ABL"]) → ["kitaplarımdan"].
    fn generate(&self, lemma: &str, morphs: Vec<String>) -> Vec<String> {
        let ms: Vec<&str> = morphs.iter().map(|s| s.as_str()).collect();
        Analyzer::global().generate(lemma, &ms)
    }

    /// Ek envanteri: (ad, tür, açıklama).
    fn morphemes(&self) -> Vec<(String, String, String)> {
        kokten::morph::MORPHS.iter().skip(1).map(|m| (m.name.to_string(), format!("{:?}", m.kind), m.desc.to_string())).collect()
    }

    /// Tablo istatistikleri.
    fn stats(&self) -> String {
        let a = Analyzer::global();
        format!("sözlük girdisi: {}; {}", a.lex.entries.len(), a.tables.stats())
    }
}

/// Kodlama sonucu.
#[pyclass(name = "Encoding", module = "kokten._kokten")]
struct PyEncoding {
    #[pyo3(get)]
    ids: Vec<u32>,
    #[pyo3(get)]
    offsets: Vec<(u32, u32)>,
    #[pyo3(get)]
    tokens: Vec<String>,
}

#[pymethods]
impl PyEncoding {
    fn __len__(&self) -> usize {
        self.ids.len()
    }
    fn __repr__(&self) -> String {
        format!("Encoding(n={}, tokens={:?})", self.ids.len(), &self.tokens[..self.tokens.len().min(12)])
    }
}

/// Kayıpsız model tokenizer'ı.
#[pyclass(name = "Tokenizer", module = "kokten._kokten")]
struct PyTokenizer {
    tok: Tokenizer,
    #[cfg(feature = "gpu")]
    gpu: Option<kokten::gpu::Gpu>,
}

#[pymethods]
impl PyTokenizer {
    #[new]
    #[pyo3(signature = (vocab=None, profile="stable", add_bos=false, add_eos=false, merge_space=true, split_digits=true))]
    fn new(py: Python<'_>, vocab: Option<&str>, profile: &str, add_bos: bool, add_eos: bool, merge_space: bool, split_digits: bool) -> PyResult<Self> {
        let p = self::profile(profile)?;
        let v = match vocab {
            Some(path) => Arc::new(Vocab::load(std::path::Path::new(path)).map_err(PyValueError::new_err)?),
            None => Arc::new(py.detach(|| kokten::vocab::default_vocab().clone())),
        };
        let cfg = TokenizerConfig { profile: p, add_bos, add_eos, merge_space, split_digits, ..Default::default() };
        Ok(PyTokenizer {
            tok: Tokenizer::with_vocab(v, cfg),
            #[cfg(feature = "gpu")]
            gpu: None,
        })
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.tok.vocab_size()
    }

    #[getter]
    fn profile(&self) -> String {
        format!("{:?}", self.tok.config.profile).to_lowercase()
    }

    /// Metni kodlar (kimlik, aralık, yüzey).
    fn encode(&self, py: Python<'_>, text: &str) -> PyEncoding {
        let e = py.detach(|| self.tok.encode(text));
        let tokens = self.tok.tokens(&e);
        PyEncoding { ids: e.ids, offsets: e.offsets, tokens }
    }

    /// Yalnız kimlikler.
    fn encode_ids(&self, py: Python<'_>, text: &str) -> Vec<u32> {
        py.detach(|| self.tok.encode(text).ids)
    }

    /// Yüzey parçaları (kimliklerin okunur hâli).
    fn tokenize(&self, py: Python<'_>, text: &str) -> Vec<String> {
        let e = py.detach(|| self.tok.encode(text));
        self.tok.tokens(&e)
    }

    /// Belgeleri paralel kodlar (GIL bırakılır).
    fn encode_batch(&self, py: Python<'_>, texts: Vec<PyBackedStr>) -> Vec<Vec<u32>> {
        let refs: Vec<&str> = texts.iter().map(|s| &**s).collect();
        py.detach(|| self.tok.encode_batch_ids(&refs))
    }

    /// Düz çıktı: (u32 LE kimlik baytları, satır sınırları). NumPy için sıfır kopyaya yakın.
    fn encode_batch_flat<'py>(&self, py: Python<'py>, texts: Vec<PyBackedStr>) -> PyResult<(Bound<'py, PyBytes>, Vec<u64>)> {
        let refs: Vec<&str> = texts.iter().map(|s| &**s).collect();
        let (bytes, offs) = py.detach(|| {
            let encs = self.tok.encode_batch_ids(&refs);
            let total: usize = encs.iter().map(|e| e.len()).sum();
            let mut bytes = Vec::with_capacity(total * 4);
            let mut offs = Vec::with_capacity(encs.len() + 1);
            offs.push(0u64);
            for e in &encs {
                for id in e {
                    bytes.extend_from_slice(&id.to_le_bytes());
                }
                offs.push((bytes.len() / 4) as u64);
            }
            (bytes, offs)
        });
        Ok((PyBytes::new(py, &bytes), offs))
    }

    /// Kimliklerden metin (kontrol kimlikleri atlanır).
    fn decode(&self, ids: Vec<u32>) -> String {
        self.tok.decode(&ids)
    }

    /// Kimliklerden ham baytlar.
    fn decode_bytes<'py>(&self, py: Python<'py>, ids: Vec<u32>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.tok.decode_bytes(&ids))
    }

    fn decode_batch(&self, py: Python<'_>, batch: Vec<Vec<u32>>) -> Vec<String> {
        py.detach(|| self.tok.decode_batch(&batch))
    }

    fn id_to_token(&self, id: u32) -> PyResult<String> {
        if (id as usize) >= self.tok.vocab_size() {
            return Err(PyValueError::new_err(format!("kimlik sözlük dışında: {id}")));
        }
        Ok(self.tok.id_to_token(id))
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tok.token_to_id(token)
    }

    /// Yüzey → kimlik eşlemi (çözülemeyen baytlar `<0xNN>` biçiminde).
    fn get_vocab<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for id in 0..self.tok.vocab_size() as u32 {
            d.set_item(self.tok.id_to_token(id), id)?;
        }
        Ok(d)
    }

    /// Kontrol kimlikleri.
    fn special_tokens(&self) -> Vec<(String, u32)> {
        kokten::vocab::SPECIALS.iter().enumerate().map(|(i, s)| (s.to_string(), i as u32)).collect()
    }

    fn save_vocab(&self, path: &str) -> PyResult<()> {
        self.tok.vocab.save(std::path::Path::new(path)).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn vocab_stats(&self) -> String {
        self.tok.vocab.stats()
    }

    // ---------------- GPU ----------------

    /// CUDA aygıtını açar ve tabloları yükler; aygıt bilgisini döndürür.
    #[pyo3(signature = (device=0))]
    fn enable_gpu(&mut self, py: Python<'_>, device: i32) -> PyResult<String> {
        #[cfg(feature = "gpu")]
        {
            let g = py
                .detach(|| kokten::gpu::Gpu::with_device(&self.tok.analyzer.tables, device))
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            let info = g.info();
            self.gpu = Some(g);
            Ok(info)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (py, device);
            Err(PyRuntimeError::new_err("bu derleme GPU desteği içermiyor"))
        }
    }

    #[getter]
    fn gpu_enabled(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.gpu.is_some()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    /// GPU ön-çözümlemeli toplu kodlama (sonuç CPU ile birebir aynıdır).
    fn encode_batch_gpu(&self, py: Python<'_>, texts: Vec<PyBackedStr>) -> PyResult<Vec<Vec<u32>>> {
        #[cfg(feature = "gpu")]
        {
            let g = self.gpu.as_ref().ok_or_else(|| PyRuntimeError::new_err("önce enable_gpu() çağırın"))?;
            let refs: Vec<&str> = texts.iter().map(|s| &**s).collect();
            py.detach(|| {
                self.tok.prefill_gpu(g, &refs).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                Ok(self.tok.encode_batch_ids(&refs))
            })
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (py, texts);
            Err(PyRuntimeError::new_err("bu derleme GPU desteği içermiyor"))
        }
    }

    /// GPU ön-çözümleme istatistiği (sözcük sayısı ve süreler) döndürür.
    fn prefill_gpu<'py>(&self, py: Python<'py>, texts: Vec<PyBackedStr>) -> PyResult<Bound<'py, PyDict>> {
        #[cfg(feature = "gpu")]
        {
            let g = self.gpu.as_ref().ok_or_else(|| PyRuntimeError::new_err("önce enable_gpu() çağırın"))?;
            let refs: Vec<&str> = texts.iter().map(|s| &**s).collect();
            let st = py.detach(|| self.tok.prefill_gpu(g, &refs)).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            let d = PyDict::new(py);
            d.set_item("unique_words", st.unique_words)?;
            d.set_item("gpu_solved", st.gpu_solved)?;
            d.set_item("cpu_fallback", st.cpu_fallback)?;
            d.set_item("seconds_collect", st.seconds_collect)?;
            d.set_item("seconds_gpu", st.seconds_gpu)?;
            d.set_item("seconds_fill", st.seconds_fill)?;
            Ok(d)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (py, texts);
            Err(PyRuntimeError::new_err("bu derleme GPU desteği içermiyor"))
        }
    }

    fn __repr__(&self) -> String {
        format!("kokten.Tokenizer(vocab_size={}, profile={:?})", self.tok.vocab_size(), self.tok.config.profile)
    }
}

/// CUDA aygıtı kullanılabilir mi?
#[pyfunction]
fn gpu_available() -> bool {
    #[cfg(feature = "gpu")]
    {
        kokten::gpu::Gpu::available()
    }
    #[cfg(not(feature = "gpu"))]
    {
        false
    }
}

/// Derlemden sözlük eğitir ve `out` yoluna kaydeder.
#[pyfunction]
#[pyo3(signature = (texts, out, vocab_size=64000, bpe_share=0.12, min_count=2))]
fn train_vocab(py: Python<'_>, texts: Vec<PyBackedStr>, out: &str, vocab_size: usize, bpe_share: f32, min_count: u64) -> PyResult<String> {
    let refs: Vec<&str> = texts.iter().map(|s| &**s).collect();
    let cfg = kokten::TrainConfig { vocab_size, bpe_share, min_count, ..Default::default() };
    let v = py.detach(|| kokten::train_vocab(Analyzer::global(), &refs, &cfg));
    v.save(std::path::Path::new(out)).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(v.stats())
}

#[pymodule]
fn _kokten(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAnalyzer>()?;
    m.add_class::<PyTokenizer>()?;
    m.add_class::<PyEncoding>()?;
    m.add_function(wrap_pyfunction!(gpu_available, m)?)?;
    m.add_function(wrap_pyfunction!(train_vocab, m)?)?;
    m.add("__version__", kokten::VERSION)?;
    Ok(())
}
