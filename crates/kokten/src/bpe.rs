//! Parça içi BPE (byte-pair encoding) geri dönüşü.
//!
//! Biçimbirim sınırları kesindir; BPE yalnız sözlükte bulunmayan **tek bir
//! yüzey parçasının içinde** çalışır (ör. bilinmeyen bir özel ad). Hiçbir
//! birleştirme parça sınırını aşamaz. Eğitim, artımlı çift sayımı ve
//! tembel öncelik kuyruğu ile O(birleştirme × etkilenen sözcük) zamanlıdır.

use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BinaryHeap;

/// Birleştirme kuralı: (sol, sağ) → yeni, sıra = öncelik.
#[derive(Clone, Debug, Default)]
pub struct Merges {
    pub rules: Vec<(u32, u32, u32)>,
    rank: FxHashMap<(u32, u32), (u32, u32)>,
}

impl Merges {
    pub fn new(rules: Vec<(u32, u32, u32)>) -> Merges {
        let mut rank = FxHashMap::default();
        for (i, &(a, b, c)) in rules.iter().enumerate() {
            rank.entry((a, b)).or_insert((i as u32, c));
        }
        Merges { rules, rank }
    }

    pub fn len(&self) -> usize {
        self.rules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Sembol dizisine birleştirmeleri sırayla uygular (yerinde).
    pub fn apply(&self, syms: &mut Vec<u32>) {
        if self.rank.is_empty() || syms.len() < 2 {
            return;
        }
        loop {
            let mut best: Option<(u32, usize, u32)> = None; // (rank, pos, new)
            for i in 0..syms.len() - 1 {
                if let Some(&(r, c)) = self.rank.get(&(syms[i], syms[i + 1])) {
                    if best.map(|b| r < b.0).unwrap_or(true) {
                        best = Some((r, i, c));
                    }
                }
            }
            match best {
                None => break,
                Some((r, _, c)) => {
                    // aynı kuralın tüm geçişlerini soldan sağa uygula
                    let mut out = Vec::with_capacity(syms.len());
                    let mut i = 0;
                    while i < syms.len() {
                        if i + 1 < syms.len() && self.rank.get(&(syms[i], syms[i + 1])).map(|x| x.0) == Some(r) {
                            out.push(c);
                            i += 2;
                        } else {
                            out.push(syms[i]);
                            i += 1;
                        }
                    }
                    *syms = out;
                    if syms.len() < 2 {
                        break;
                    }
                }
            }
        }
    }
}

#[derive(PartialEq, Eq)]
struct Cand {
    count: i64,
    pair: (u32, u32),
}
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        // büyük sayım önce; eşitlikte küçük çift (belirlenimci)
        self.count.cmp(&o.count).then_with(|| o.pair.cmp(&self.pair))
    }
}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

/// BPE eğitimi.
///
/// * `words`: sembol dizileri ve sıklıkları
/// * `concat`: iki sembolün bayt yüzeyini birleştirip (yeni ya da mevcut) kimlik döndürür
/// * `max_merges`: en çok birleştirme
/// * `min_count`: bu sayımın altındaki çiftler birleştirilmez
pub fn train<F>(words: &mut [(Vec<u32>, i64)], max_merges: usize, min_count: i64, mut concat: F) -> Vec<(u32, u32, u32)>
where
    F: FnMut(u32, u32) -> u32,
{
    let mut pair_count: FxHashMap<(u32, u32), i64> = FxHashMap::default();
    let mut where_: FxHashMap<(u32, u32), FxHashSet<u32>> = FxHashMap::default();
    for (wi, (syms, c)) in words.iter().enumerate() {
        for p in syms.windows(2) {
            let k = (p[0], p[1]);
            *pair_count.entry(k).or_insert(0) += *c;
            where_.entry(k).or_default().insert(wi as u32);
        }
    }
    let mut heap: BinaryHeap<Cand> = pair_count.iter().map(|(&pair, &count)| Cand { count, pair }).collect();
    let mut rules = Vec::new();
    while rules.len() < max_merges {
        let Some(top) = heap.pop() else { break };
        let cur = *pair_count.get(&top.pair).unwrap_or(&0);
        if cur != top.count {
            if cur > 0 {
                heap.push(Cand { count: cur, pair: top.pair });
            }
            continue;
        }
        if cur < min_count {
            break;
        }
        let (a, b) = top.pair;
        let new = concat(a, b);
        rules.push((a, b, new));
        let affected: Vec<u32> = where_.remove(&top.pair).map(|s| s.into_iter().collect()).unwrap_or_default();
        pair_count.remove(&top.pair);
        let mut touched: FxHashSet<(u32, u32)> = FxHashSet::default();
        for wi in affected {
            let (syms, c) = &mut words[wi as usize];
            let c = *c;
            // eski çiftleri düş
            for p in syms.windows(2) {
                let k = (p[0], p[1]);
                if k == (a, b) {
                    continue;
                }
                if let Some(x) = pair_count.get_mut(&k) {
                    *x -= c;
                    touched.insert(k);
                }
            }
            // birleştir
            let mut out = Vec::with_capacity(syms.len());
            let mut i = 0;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == a && syms[i + 1] == b {
                    out.push(new);
                    i += 2;
                } else {
                    out.push(syms[i]);
                    i += 1;
                }
            }
            *syms = out;
            // yeni çiftleri ekle
            for p in syms.windows(2) {
                let k = (p[0], p[1]);
                *pair_count.entry(k).or_insert(0) += c;
                where_.entry(k).or_default().insert(wi);
                touched.insert(k);
            }
        }
        for k in touched {
            if let Some(&cnt) = pair_count.get(&k) {
                if cnt > 0 {
                    heap.push(Cand { count: cnt, pair: k });
                } else {
                    pair_count.remove(&k);
                }
            }
        }
    }
    rules
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_frequent_pairs() {
        // semboller: a=1 b=2 c=3
        let mut words = vec![(vec![1, 2, 3], 10), (vec![1, 2], 5), (vec![2, 3], 1)];
        let mut next = 100u32;
        let rules = train(&mut words, 2, 2, |_, _| {
            next += 1;
            next
        });
        assert_eq!(rules[0], (1, 2, 101));
        let m = Merges::new(rules);
        let mut s = vec![1, 2, 3];
        m.apply(&mut s);
        assert_eq!(s, vec![102]);
    }
}
