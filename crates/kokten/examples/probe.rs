use kokten::*;
fn main() {
    let t0 = std::time::Instant::now();
    let (lx, t) = tables::build_default();
    eprintln!("kurulum: {:?}  {}", t0.elapsed(), t.stats());
    eprintln!("girdi: {}, atlanan: {}, uyuşmayan: {}", lx.entries.len(), lx.skipped, lx.mismatched);
    for w in std::env::args().skip(1) {
        let f = alphabet::fold(&w).unwrap();
        let caps = (f.first_upper() as u8) | ((f.all_upper() as u8) << 1);
        let res = search::all(&t, &f.codes, caps, 400, 12);
        println!("== {w}");
        for r in res {
            let v = r.variant as usize;
            let e = lx.entry(t.v_entry[v]);
            let mut s = format!("  [{:4}] {}({}) {}", r.cost, e.lemma, e.tag, alphabet::to_string(&f.codes[..r.root_end as usize]));
            let mut p = r.root_end as usize;
            for st in &r.steps {
                s += &format!(" +{}:{}", alphabet::to_string(&f.codes[p..st.end as usize]), morph::info(st.morph).name);
                p = st.end as usize;
            }
            println!("{s}");
        }
    }
}
