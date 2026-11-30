//! # Kökten — Türkçe için kök ve ek farkındalıklı tokenizer
//!
//! Kökten bir sözcüğü harf dizisi olarak değil, **kök + ek zinciri** olarak
//! görür: `Gözlükçülerimizden` → `Göz · lük · çü · ler · imiz · den`.
//!
//! Katmanlar:
//!
//! 1. [`alphabet`] — Türkçe büyük/küçük harf ve birleşen işaret katlaması.
//! 2. [`lexicon`] — 47 bin kayıtlık söz varlığı, ses değişkeleri, sık kök önseli.
//! 3. [`morph`] / [`grammar`] — ek envanteri, ses uyumu, ek dizilimi grafiği.
//! 4. [`tables`] / [`search`] — tek seferlik derlenen düz tablolar ve açık
//!    yığınlı arama (CPU ve GPU aynı tabloları kullanır).
//! 5. [`analyzer`] — zengin çözüm kaydı: kök, sözlükbirim, ek işlevleri, aralıklar.
//! 6. [`rank`] — bağlam profilleri (kararlı / üretici / belge) ile aday sıralama.
//! 7. [`pretok`] — kayıpsız ön bölütleme (URL, e-posta, sayı, kesme, emoji…).
//! 8. [`vocab`] / [`encoder`] — her kimliğin sabit bayt yüzeyi olan kayıpsız
//!    model sözlüğü, parça içi BPE ve bayt geri dönüşü.
//! 9. [`gpu`] — CUDA sürücüsü üzerinden toplu çözümleme.
//!
//! ```no_run
//! use kokten::{Analyzer, Tokenizer};
//! let a = Analyzer::global().best("Gözlükçülerimizden");
//! assert_eq!(a.segmentation(), "Göz+lük+çü+ler+imiz+den");
//! let tok = Tokenizer::new();
//! let enc = tok.encode("Evlerimizden geldik.");
//! assert_eq!(tok.decode(&enc.ids), "Evlerimizden geldik.");
//! ```

pub mod alphabet;
pub mod analyzer;
pub mod bpe;
pub mod datrie;
pub mod encoder;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod grammar;
pub mod lexicon;
pub mod morph;
pub mod numbers;
pub mod phon;
pub mod pretok;
pub mod rank;
pub mod search;
pub mod tables;
pub mod train;
pub mod vocab;

pub use analyzer::{Analysis, Analyzer, Piece, PieceKind, UnitAnalysis};
pub use encoder::{Encoding, Tokenizer, TokenizerConfig};
pub use rank::Profile;
pub use train::{train_vocab, TrainConfig};
pub use vocab::Vocab;

/// Kütüphane sürümü.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
