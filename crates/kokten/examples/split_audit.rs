use kokten::*;
fn main() {
    let an = Analyzer::global();
    let mut seen = std::collections::HashSet::new();
    let mut by_morph: std::collections::BTreeMap<&str, Vec<String>> = Default::default();
    let mut n = 0;
    for e in &an.lex.entries {
        if !matches!(e.pos, lexicon::Pos::Noun | lexicon::Pos::Adj | lexicon::Pos::Verb) { continue; }
        let w = alphabet::turkish_lowercase(&e.lemma);
        if !seen.insert(w.clone()) { continue; }
        let a = an.best(&w);
        if a.pieces.len() > 1 && a.morphs.iter().all(|m| morph::info(morph::by_name(m).unwrap()).kind == morph::Kind::Derivation) {
            n += 1;
            by_morph.entry(a.morphs.last().copied().unwrap()).or_default().push(a.segmentation());
        }
    }
    println!("türetimle bölünen sözlük girdisi: {n}");
    for (m, v) in &by_morph {
        println!("{m} ({}): {}", v.len(), v.iter().take(40).cloned().collect::<Vec<_>>().join(" "));
    }
}
