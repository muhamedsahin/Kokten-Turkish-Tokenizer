// Kökten — GPU çözümleme çekirdeği.
//
// `search.rs` içindeki `search_word` + `dfs` (Best kipi) işlevlerinin birebir
// karşılığıdır: aynı düz tablolar, aynı deneme sırası, aynı budama ve eşitlikte
// ilk bulunanı seçme kuralı. Her iş parçacığı bir sözcüğü çözer.
//
// Derleme (yalnız tabloları değiştirdiğinizde gerekir):
//   nvcc -fatbin -O3 -gencode arch=compute_75,code=[sm_75,compute_75] \
//        -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
//        -o kernel.fatbin kernel.cu

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define MAX_DEPTH 20
#define MAX_STEPS 60000u
#define NOT_FINAL 32767
#define NX_E 8
#define TF_DERIV 1
#define TF_VERBAL_OUT 2
#define CONFIRMED_DERIV_COST 40
#define NEG_BOUND 400
#define CAP_PENALTY 300
#define CAP_FIRST 1
#define CAP_ALL 2
#define VF_PROPER 1
#define VF_ABBR 2
#define VF_NONSTD 4
#define VF_COMMON 32
#define VF_OPAQUE 64
#define MIN_CONFIRM_ROOT 3
#define POSC_NOMINAL 0
#define POSC_VERBAL 1
#define INT_MAX_ 2147483647

// Rust tarafındaki `gpu::DeviceTables` ile aynı sırada olmalıdır.
struct Tables {
    const u64* t_mask;
    const u32* t_first;
    const int* t_value;
    const u32* vr_start;
    const u16* vr_len;
    const u8* v_state;
    const u8* v_key;
    const u8* v_vclass;
    const u8* v_mask;
    const u8* v_req;
    const u8* v_forbid;
    const short* v_cost;
    const u8* v_flags;
    const u8* v_posc;
    const u16* st_off;
    const short* st_final;
    const u8* tr_morph;
    const u8* tr_to;
    const short* tr_cost;
    const u8* tr_flags;
    const u32* m_base;
    const u8* m_shift;
    const u8* m_mask;
    const u8* m_groups;
    const u32* slot_start;
    const u8* slot_count;
    const u32* a_off;
    const u8* a_len;
    const u8* a_first;
    const u8* a_key;
    const u8* a_vclass;
    const u8* a_mask;
    const u8* a_req;
    const u8* a_forbid;
    const short* a_pen;
    const u8* a_chars;
};

struct Frame {
    int cost;
    u32 ai;
    u32 aend;
    u16 next_t;
    u16 tend;
    u16 cur_t;
    u8 pos;
    u8 key;
    u8 vclass;
    u8 mask;
    u8 req;
    u8 forbid;
};

__device__ __forceinline__ int trie_child(const Tables& T, int s, u8 c) {
    u64 m = T.t_mask[s];
    u64 bit = 1ull << c;
    if ((m & bit) == 0) return -1;
    return (int)T.t_first[s] + __popcll(m & (bit - 1));
}

// Sözlükte gövde var mı; varsa en düşük maliyet (yoksa INT_MAX_).
__device__ int confirmed(const Tables& T, const u8* w, int len, bool verbal) {
    int s = 0;
    for (int i = 0; i < len; i++) {
        s = trie_child(T, s, w[i]);
        if (s < 0) return INT_MAX_;
    }
    int gid = T.t_value[s];
    if (gid < 0) return INT_MAX_;
    u32 st = T.vr_start[gid];
    u32 en = st + T.vr_len[gid];
    u8 want = verbal ? POSC_VERBAL : POSC_NOMINAL;
    int best = INT_MAX_;
    for (u32 v = st; v < en; v++) {
        if (T.v_posc[v] == want && T.v_req[v] == 0 && T.v_forbid[v] == 0 &&
            (T.v_flags[v] & (VF_NONSTD | VF_PROPER | VF_ABBR | VF_OPAQUE)) == 0) {
            int c = T.v_cost[v];
            if (c < best) best = c;
        }
    }
    return best;
}

struct Best {
    int cost;
    u32 variant;
    u8 root_end;
    u8 n;
    u8 morph[MAX_DEPTH];
    u8 end[MAX_DEPTH];
};

__device__ __forceinline__ void record(Best& b, u32 variant, u8 root_end, const u8* pm, const u8* pe, int n, int total) {
    b.cost = total;
    b.variant = variant;
    b.root_end = root_end;
    b.n = (u8)n;
    for (int k = 0; k < n; k++) {
        b.morph[k] = pm[k];
        b.end[k] = pe[k];
    }
}

__device__ void dfs(const Tables& T, const u8* w, int n, u32 variant, u8 pos0, u8 state0, u8 key0, u8 vcls0, u8 mask0,
                    u8 req0, u8 forbid0, int cost0, int confirm, Best& best, u32& budget) {
    Frame stack[MAX_DEPTH + 1];
    u8 pm[MAX_DEPTH];
    u8 pe[MAX_DEPTH];
    int sp = 0;
    stack[0].pos = pos0;
    stack[0].key = key0;
    stack[0].vclass = vcls0;
    stack[0].mask = mask0;
    stack[0].req = req0;
    stack[0].forbid = forbid0;
    stack[0].cost = cost0;
    stack[0].next_t = T.st_off[state0];
    stack[0].tend = T.st_off[state0 + 1];
    stack[0].cur_t = 0;
    stack[0].ai = 0;
    stack[0].aend = 0;
    if ((int)pos0 == n) {
        short fc = T.st_final[state0];
        if (fc != NOT_FINAL && (mask0 & NX_E) != 0 && req0 == 0) {
            int total = cost0 + fc;
            if (total < best.cost) record(best, variant, pos0, pm, pe, 0, total);
        }
        return;
    }
    for (;;) {
        if (budget == 0) return;
        budget--;
        Frame& f = stack[sp];
        if (f.ai < f.aend) {
            u32 a = f.ai;
            f.ai++;
            int pos = f.pos;
            int len = T.a_len[a];
            if (pos + len > n || (T.a_first[a] & f.mask) == 0) continue;
            const u8* ac = T.a_chars + T.a_off[a];
            bool eq = true;
            for (int k = 0; k < len; k++) {
                if (w[pos + k] != ac[k]) { eq = false; break; }
            }
            if (!eq) continue;
            int ti = f.cur_t;
            int cost = f.cost + T.tr_cost[ti] + T.a_pen[a];
            u8 tf = T.tr_flags[ti];
            bool allow = confirm == 2 || (confirm == 1 && (tf & TF_VERBAL_OUT) == 0);
            if (allow && (tf & TF_DERIV) != 0 && len >= 2) {
                int vc = confirmed(T, w, pos + len, (tf & TF_VERBAL_OUT) != 0);
                if (vc != INT_MAX_) {
                    int c1 = f.cost + CONFIRMED_DERIV_COST;
                    int c2 = vc - 1;
                    cost = (c1 < c2 ? c1 : c2) + T.a_pen[a];
                }
            }
            if (best.cost != INT_MAX_ && cost - NEG_BOUND >= best.cost) continue;
            if (sp >= MAX_DEPTH) continue;
            u8 to = T.tr_to[ti];
            int end = pos + len;
            pm[sp] = T.tr_morph[ti];
            pe[sp] = (u8)end;
            if (end == n) {
                short fc = T.st_final[to];
                if (fc != NOT_FINAL && (T.a_mask[a] & NX_E) != 0 && T.a_req[a] == 0) {
                    int total = cost + fc;
                    if (total < best.cost) record(best, variant, pos0, pm, pe, sp + 1, total);
                }
                continue;
            }
            sp++;
            Frame& g = stack[sp];
            g.pos = (u8)end;
            g.key = T.a_key[a];
            g.vclass = T.a_vclass[a];
            g.mask = T.a_mask[a];
            g.req = T.a_req[a];
            g.forbid = T.a_forbid[a];
            g.cost = cost;
            g.next_t = T.st_off[to];
            g.tend = T.st_off[to + 1];
            g.cur_t = 0;
            g.ai = 0;
            g.aend = 0;
        } else if (f.next_t < f.tend) {
            int ti = f.next_t;
            f.next_t++;
            f.cur_t = (u16)ti;
            u8 m = T.tr_morph[ti];
            u8 gr = T.m_groups[m];
            if ((f.req != 0 && (gr & f.req) == 0) || (f.forbid & gr) != 0) {
                f.ai = 0;
                f.aend = 0;
                continue;
            }
            u32 cls = (u32)((f.vclass >> T.m_shift[m]) & T.m_mask[m]);
            u32 slot = T.m_base[m] + (u32)f.key + (cls << 8);
            f.ai = T.slot_start[slot];
            f.aend = f.ai + T.slot_count[slot];
        } else {
            if (sp == 0) return;
            sp--;
        }
    }
}

__device__ __forceinline__ int cap_penalty(u8 flags, u8 caps) {
    if (flags & VF_ABBR) return (caps & CAP_ALL) ? 0 : CAP_PENALTY;
    if ((flags & VF_PROPER) && (caps & CAP_FIRST) == 0) return CAP_PENALTY;
    return 0;
}

extern "C" __global__ void kokten_best(Tables T, const u8* __restrict__ words, const u32* __restrict__ offsets,
                                       const u8* __restrict__ caps, int n_words, int* out_cost, u32* out_variant,
                                       u8* out_root_end, u8* out_n, u8* out_steps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_words) return;
    const u8* w = words + offsets[i];
    int n = (int)(offsets[i + 1] - offsets[i]);
    Best best;
    best.cost = INT_MAX_;
    best.variant = 0xFFFFFFFFu;
    best.root_end = 0;
    best.n = 0;
    if (n > 0 && n <= 250) {
        u32 budget = MAX_STEPS;
        u8 cp = caps[i];
        int s = 0;
        for (int k = 0; k < n; k++) {
            s = trie_child(T, s, w[k]);
            if (s < 0) break;
            int gid = T.t_value[s];
            if (gid < 0) continue;
            u32 st = T.vr_start[gid];
            u32 en = st + T.vr_len[gid];
            for (u32 v = st; v < en; v++) {
                int cost = T.v_cost[v] + cap_penalty(T.v_flags[v], cp);
                u8 fl = T.v_flags[v];
                int confirm = (fl & (VF_PROPER | VF_ABBR)) ? 0 : ((fl & VF_COMMON) ? 2 : (k + 1 >= MIN_CONFIRM_ROOT ? 1 : 0));
                dfs(T, w, n, v, (u8)(k + 1), T.v_state[v], T.v_key[v], T.v_vclass[v], T.v_mask[v], T.v_req[v],
                    T.v_forbid[v], cost, confirm, best, budget);
            }
        }
    }
    out_cost[i] = best.cost;
    out_variant[i] = best.variant;
    out_root_end[i] = best.root_end;
    out_n[i] = best.n;
    u8* os = out_steps + (size_t)i * (MAX_DEPTH * 2);
    for (int k = 0; k < best.n; k++) {
        os[2 * k] = best.morph[k];
        os[2 * k + 1] = best.end[k];
    }
}
