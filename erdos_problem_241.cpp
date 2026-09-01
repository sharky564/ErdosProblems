// fast2_par.cpp — std::jthread-parallel fast2 (max-B3 search, Erdos #241), C++23.
//
// Same search as fast2.cpp (see the header there for the algorithm). The
// per-n decision search parallelizes over the SECOND element a2 (the first is
// pinned to 1 by translation): every {1, a2} is a valid B3 prefix and the
// subtrees are independent. a2 values are handed out via an atomic counter
// (dynamic scheduling - subtree costs vary by orders of magnitude); all
// mutable search state is thread_local; an atomic flag stops everyone as soon
// as a witness is found. For n with no witness - the expensive case - the
// whole tree is exhausted regardless of order, so results and node counts are
// deterministic and match fast2 exactly.
//
// Pinning BOTH ends (the big win: ~12x). target is always f(n-1)+1 and the
// first element is pinned to 1 by translation, so any witness has span exactly
// n-1 - it MUST contain n, or it would fit in [1, n-1] and contradict f(n-1).
// So the search starts from the 2-element prefix {1, n} and only ever chooses
// MIDDLE elements in (1, n). Because n is in A from the outset, its pairwise
// and triple sums are in P and T at every level, and the dead-set scan prunes
// candidates that clash with n immediately instead of only when the clash
// happens to surface. Exhaustive-case nodes drop ~90%.
//
// Two things this breaks if you are not careful, both of which cost real
// debugging here:
//   - extend() must shift the FULL width of Abits/P (AWn / PWn). The old
//     (x>>6)+1 and ((2x)>>6)+1 bounds assume x is the largest element placed
//     so far; with n pinned up front a middle x < n would silently never
//     generate the pair x+n, and f(n) comes out too large.
//   - worker() must VALIDATE its x2 before extending. With the old {1, x2}
//     prefix any 2-set is B3 so no check was needed; x2 now joins {1, n} and
//     can genuinely conflict.
// The bound also becomes minspan[r+1], not minspan[r]: the r remaining middles
// plus the already-placed n form r+1 elements that must fit in [x, n].
//
// Validity depends on target == f(n-1)+1, which main()'s loop maintains by
// construction. Reusing this search to test an arbitrary target for a given n
// would make the pinning UNSOUND.
//
// REFLECTION SYMMETRY (a further ~1.4x). x -> N+1-x is the only nontrivial map
// preserving B3-ness inside [1,N] (an affine ax+b needs a = +-1), and with both
// ends pinned it sends the search space to itself. So it suffices to search
// only the sets that are lex <= their own mirror, which for middles
// m1 < ... < mr means m1 <= N+1-mr, i.e. mr <= N+1-m1. Every middle is <= mr,
// so the moment m1 = x2 is fixed at the root, NO later element may exceed
// N+1-x2 - one thread_local cap (xcap), checked for free as the candidate
// window's upper end. The comparison is non-strict, so a mirror-invariant set
// survives under both orderings and no witness is lost. Feeding the same
// inequality back into the root gives 2*m1 <= N+2-minspan[target-2], which
// tightens x2max as well.
// Verified: f(n) identical to the unpinned search for n=1..200, and all 200
// witnesses independently re-checked as genuine B3 sets of the claimed size.
//
// WHERE THE TIME GOES (n=200, the exhaustive case, measured by doubling each
// component in place - idempotent, so node counts stay identical and the delta
// is that component's true marginal cost):
//   dead scans 17%   T update 14%   P update 9%   2x+a check 3%   rest: the
//   node itself (window setup, popcounts, candidate loop, recursion).
// By depth, 80% of nodes sit at r=2 with 1.9 candidates examined apiece, and
// 59% of all nodes find an EMPTY window. The tree is deep and narrow, so node
// COUNT is what matters - which is why the symmetry cut above is worth more
// than any amount of tuning inside a node.
//
// Rejected after measuring (all sound, all slower - do not re-derive):
//   - Multiple OR accumulators in dead_word to break the dependency chain:
//     +16%. clang already reassociates that reduction; the manual version
//     only added prologue and register pressure.
//   - Computing a child's candidate set in the PARENT, so the T update could
//     be skipped for the 59% of children that are empty. The identity
//        D_{c+1} = D_c u U_{p in dP}(T_c >> p) u x + (P_{c+1} (-) P_{c+1})
//     is exact (it reproduced every exhaustive node count to the digit), but
//     the third term costs more than the whole-window scan it replaces: per
//     candidate it asks whether P holds two elements y-x apart, and P is
//     sparse in its low words so the early exit rarely fires early. +80%.
//   - Its cheap half alone (drop the third term, keep it as a conservative
//     filter): predicts only 6% of the empty children. The pair-difference
//     term is what does the killing.
//   - One-step lookahead before descending: see the note in dfs().
//
// Build:  clang++ -std=c++23 -O3 -march=x86-64-v3 -funroll-loops \
//              -fno-pie -no-pie -pthread -o erdos_241 erdos_problem_241.cpp
//         Measured on Zen 5, and NOT what it was before the dead scans went
//         branch-free - re-measure after touching shr_at:
//           x86-64 0.352  v2 0.346  v3 0.290  v4 0.329  native 0.354
//         v3 is now worth 17%, not the 4% it used to be, because shr_at's two
//         variable shifts map onto BMI2 shrx/shlx. -march=native is a TRAP
//         here: 22% slower than v3, and g++ trails clang by 14%.
//         -fno-pie -no-pie is worth 3% - the search state is all thread_local
//         and non-PIE gets it at a static offset.
// Usage:  NT=16 ./fast2_par [maxN] [resume_file]     (NT defaults to all cores)
// Output: n f(n) t_seconds nodes : witness           (same format as fast2)

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using u64 = std::uint64_t;
using u16 = std::uint16_t;

constexpr int MAXN = 1024;
constexpr int MAXK = 40;
constexpr int PAD  = 6;
constexpr int TWmax = (3 * MAXN) / 64 + PAD;
constexpr int PWmax = (2 * MAXN) / 64 + PAD;
constexpr int AWmax = MAXN / 64 + PAD;
constexpr int PLmax = (MAXK * (MAXK + 1)) / 2;   // |P| for a k-set: pairs + doubles

static unsigned detect_threads()
{
    if (const char* e = std::getenv("NT")) { const int v = std::atoi(e); if (v > 0) return unsigned(v); }
    const unsigned h = std::thread::hardware_concurrency();
    return h ? h : 1;
}
const unsigned NUM_THREADS = detect_threads();

// ---- shared, read-only during the parallel region ----
static int ftab[MAXN + 1];
static int minspan[MAXK + 2];
static int N, target, TWn, PWn, AWn;

// ---- shared, synchronized ----
static std::atomic<bool> g_found;
static std::atomic<long long> g_nodes;
static std::atomic<int> g_next;        // next a2 to hand out
static int g_out[MAXK];                // written once by the winning thread

// ---- per-thread search state ----
static thread_local u64 Tl[MAXK][TWmax];
static thread_local u64 Pl[MAXK][PWmax];
static thread_local u64 Abits[AWmax];
static thread_local int chosen[MAXK];
// P as an explicit position list, not just a bitset. Every dead-set scan walks
// P element by element, and re-extracting those positions from the bitset
// (countr_zero / m &= m-1 / word loop) cost more than the shift-OR it feeds.
// One flat array suffices: a child only ever APPENDS its new pair sums, so
// plen[c] alone restores the parent's view - retract is free and siblings
// simply overwrite. Appending never needs a duplicate check because A is B3
// (hence Sidon), so every new pair sum a+x is distinct from all existing ones.
static thread_local u16 plist[PLmax];
static thread_local int plen[MAXK];
static thread_local long long nodes;
static thread_local int xcap;          // reflection cap on every middle (see worker)

constexpr void or_shift(u64* dst, const u64* src, int shift, int nw)
{
    const int ws = shift >> 6, bs = shift & 63;
    if (bs == 0)
    {
        for (int i = 0; i < nw; ++i) dst[ws + i] |= src[i];
    }
    else
    {
        for (int i = 0; i < nw; ++i)
        {
            dst[ws + i]     |= src[i] << bs;
            dst[ws + i + 1] |= src[i] >> (64 - bs);
        }
    }
}

// x is dead iff x + p is a triple sum for some pair sum p, i.e. dead = T (-) P.
// All three scanners below walk P's positions and OR a shifted slice of T.
//
// The shift is written branch-free: the natural (v >> bs) | (v' << (64 - bs))
// is UB at bs == 0, which is why these used to branch on it. Shifting by
// (63 - bs) and then by 1 more is the same value for bs >= 1 and correctly
// yields 0 at bs == 0, so the branch disappears. Costs one extra word read
// per position at bs == 0 - absorbed by PAD.
static inline u64 shr_at(const u64* t, int bs)
{
    return (t[0] >> bs) | ((t[1] << (63 - bs)) << 1);
}

static inline void accumulate_dead(u64* dead, const u64* B, const u16* pl,
                                   int pn, int w0, int w1)
{
    for (int i = 0; i < pn; ++i)
    {
        const int p = pl[i], base = p >> 6, bs = p & 63;
        for (int j = w0; j <= w1; ++j) dead[j] |= shr_at(B + j + base, bs);
    }
}

static inline u64 dead_word(const u64* T, const u16* pl, int pn, int wi)
{
    u64 dd = 0;
    for (int i = 0; i < pn; ++i) dd |= shr_at(T + wi + (pl[i] >> 6), pl[i] & 63);
    return dd;
}

static inline void dead_word2(const u64* T, const u16* pl, int pn, int wi,
                              u64& d0, u64& d1)
{
    u64 a = 0, b = 0;
    for (int i = 0; i < pn; ++i)
    {
        const int p = pl[i], base = wi + (p >> 6), bs = p & 63;
        a |= shr_at(T + base, bs);
        b |= shr_at(T + base + 1, bs);
    }
    d0 = a; d1 = b;
}


inline void extend(int c, int x)
{
    Abits[x >> 6] |= u64(1) << (x & 63);
    chosen[c] = x;
    u64* Pn = Pl[c + 1];
    std::memcpy(Pn, Pl[c], PWn * sizeof(u64));
    // The new pair sums are exactly {a + x : a in A}, and chosen[0..c] is A
    // (x included, so 2x is covered). Setting those c+1 bits directly beats
    // or_shift(Pn, Abits, x, AWn): A is sparse - c+1 bits, never more than
    // MAXK - while Abits spans AWn words whatever it holds. It also sidesteps
    // the trap that made this a full-width shift in the first place, since
    // the elements are enumerated rather than scanned up to the largest.
    int n = plen[c];
    for (int i = 0; i <= c; ++i)
    {
        const int p = chosen[i] + x;
        plist[n++] = u16(p);
        Pn[p >> 6] |= u64(1) << (p & 63);
    }
    plen[c + 1] = n;
    std::memcpy(Tl[c + 1], Tl[c], TWn * sizeof(u64));
    or_shift(Tl[c + 1], Pn, x, PWn);
}

// Full candidate test for adding x to the level-c set - the same four checks
// the dfs candidate loop applies inline. Needed in worker() now that the
// pinned prefix is {1, N}: x2 joins a 2-element set, so unlike the old
// {1, x2} prefix it is NOT automatically B3.
static inline bool viable(int c, int x)
{
    const u64* T = Tl[c];
    const u64* P = Pl[c];
    if ((T[(3 * x) >> 6] >> ((3 * x) & 63)) & 1) return false;
    if ((P[(2 * x) >> 6] >> ((2 * x) & 63)) & 1) return false;
    const int sh = 2 * x, base = sh >> 6, bs = sh & 63;
    if (bs == 0)
    {
        for (int j = 0; j < AWn; ++j)
            if (T[j + base] & Abits[j]) return false;
    }
    else
    {
        for (int j = 0; j < AWn; ++j)
        {
            u64 t = (T[j + base] >> bs) | (T[j + base + 1] << (64 - bs));
            if (t & Abits[j]) return false;
        }
    }
    if ((dead_word(T, plist, plen[c], x >> 6) >> (x & 63)) & 1) return false;
    return true;
}

inline void retract(int x) { Abits[x >> 6] &= ~(u64(1) << (x & 63)); }

static void dfs(int c, int start)
{
    if (g_found.load(std::memory_order_relaxed)) [[unlikely]] return;
    if (c == target) [[unlikely]]
    {
        if (!g_found.exchange(true))
        {
            std::memcpy(g_out, chosen, c * sizeof(int));
            std::sort(g_out, g_out + c);   // N is placed second, not last
        }
        return;
    }
    // r elements still to place, all of them MIDDLES in (start, N). Together
    // with the already-placed N they form a B3 set of size r+1 inside [x, N],
    // so a choice x needs span N-x+1 >= minspan[r+1].
    const int r = target - c;
    const int xb = N + 1 - minspan[r + 1];
    if (xb < start) return;

    // N is already in A, so middles are strictly below it - and the reflection
    // symmetry caps them further at N+1-m1 (see worker).
    const int xw = xcap;
    if (xw < start) return;

    const u64* T = Tl[c];
    const u64* P = Pl[c];
    const int aw = (N >> 6) + 1;          // A contains N
    const u16* pl = plist;
    const int pn = plen[c];
    const int w0 = start >> 6, w1 = xw >> 6;

    u64 alive[AWmax];
    for (int i = w0; i <= w1; ++i) alive[i] = ~u64(0);
    alive[w0] &= ~u64(0) << (start & 63);
    alive[w1] &= (xw & 63) == 63 ? ~u64(0) : (u64(1) << ((xw & 63) + 1)) - 1;

    if (w1 == w0)
    {
        alive[w0] &= ~dead_word(T, pl, pn, w0);
    }
    else if (w1 == w0 + 1)
    {
        u64 d0, d1;
        dead_word2(T, pl, pn, w0, d0, d1);
        alive[w0]     &= ~d0;
        alive[w0 + 1] &= ~d1;
    }
    else
    {
        u64 dead[AWmax];
        for (int i = w0; i <= w1; ++i) dead[i] = 0;
        accumulate_dead(dead, T, pl, pn, w0, w1);
        for (int i = w0; i <= w1; ++i) alive[i] &= ~dead[i];
    }

    int remaining = 0;
    for (int i = w0; i <= w1; ++i) remaining += std::popcount(alive[i]);
    if (remaining < r) return;

    // Tried and rejected: a one-step lookahead requiring an alive candidate
    // in (x, min(xcap, N+1-minspan[r])] before descending (sound - alive only
    // shrinks with depth, so this node's set covers the child's). It pruned
    // 1074 nodes out of 1.74e9 and cost 4% - the child's window is essentially
    // never empty at the point the parent's own checks have passed.
    for (int i = w0; i <= w1; ++i)
    {
        u64 w = alive[i];
        while (w)
        {
            const int x = (i << 6) + std::countr_zero(w);
            w &= w - 1;
            if (x > xb) return;
            if (remaining < r) return;
            --remaining;
            ++nodes;
            if ((T[(3 * x) >> 6] >> ((3 * x) & 63)) & 1) continue;
            if ((P[(2 * x) >> 6] >> ((2 * x) & 63)) & 1) continue;
            {
                const int sh = 2 * x, base = sh >> 6, bs = sh & 63;
                bool bad = false;
                if (bs == 0)
                {
                    for (int j = 0; j < aw; ++j)
                        if (T[j + base] & Abits[j]) { bad = true; break; }
                }
                else
                {
                    for (int j = 0; j < aw; ++j)
                    {
                        u64 t = (T[j + base] >> bs) | (T[j + base + 1] << (64 - bs));
                        if (t & Abits[j]) { bad = true; break; }
                    }
                }
                if (bad) continue;
            }
            extend(c, x);
            dfs(c + 1, x + 1);
            retract(x);
            if (g_found.load(std::memory_order_relaxed)) [[unlikely]] return;
        }
    }
}

static void worker(int x2max)
{
    while (true)
    {
        const int x2 = g_next.fetch_add(1, std::memory_order_relaxed);
        if (x2 > x2max || g_found.load(std::memory_order_relaxed)) break;
        nodes = 0;
        std::memset(Abits, 0, sizeof(u64) * ((N >> 6) + 2));
        plen[0] = 0;
        // Pin BOTH ends: 1 by translation, N because the witness is forced to
        // contain it (see the header). Any 2-element set is B3, so {1,N} is a
        // valid prefix. x2 is then the first MIDDLE element.
        extend(0, 1);
        extend(1, N);
        ++nodes;
        // Reflection symmetry x -> N+1-x maps a B3 subset of [1,N] containing
        // both 1 and N to another one, so it suffices to search the sets that
        // are lex <= their own mirror image. With middles m1 < ... < mr that
        // condition starts with m1 <= N+1-mr, i.e. mr <= N+1-m1; every middle
        // is <= mr, so once m1 = x2 is fixed NO element may exceed N+1-x2.
        // (Non-strict, so mirror-invariant sets survive in both orders - we
        // never lose a witness.)
        xcap = N + 1 - x2;
        if (viable(2, x2))
        {
            extend(2, x2);
            dfs(3, x2 + 1);
            retract(x2);
        }
        retract(N);
        retract(1);
        g_nodes.fetch_add(nodes, std::memory_order_relaxed);
    }
}

static int load_resume(const char* path, int* wit, int& witlen)
{
    std::ifstream fin(path);
    if (!fin) return 0;
    int last = 0;
    for (std::string line; std::getline(fin, line);)
    {
        std::istringstream ss(line);
        int n, k; double t; long long nd; char colon;
        if (!(ss >> n >> k >> t >> nd >> colon) || colon != ':') break;
        if (n != last + 1 || n > MAXN) break;
        ftab[n] = k;
        int w[MAXK], c = 0, v;
        while (c < MAXK && ss >> v) w[c++] = v;
        if (c == k) { std::memcpy(wit, w, c * sizeof(int)); witlen = c; }
        last = n;
    }
    return last;
}

int main(int argc, char** argv)
{
    int nmax = argc > 1 ? std::atoi(argv[1]) : 300;
    if (nmax > MAXN) nmax = MAXN;

    ftab[0] = 0;
    static int wit[MAXK];
    int witlen = 0;
    int first_n = 1;

    if (argc > 2)
    {
        if (int last = load_resume(argv[2], wit, witlen); last > 0)
        {
            first_n = last + 1;
            std::cerr << std::format("resuming after n={} (f={})\n", last, ftab[last]);
        }
    }
    int prevk = ftab[first_n - 1];
    std::cerr << std::format("{} threads\n", NUM_THREADS);

    for (int n = first_n; n <= nmax; ++n)
    {
        const auto t0 = std::chrono::steady_clock::now();
        target = prevk + 1;
        g_nodes = 0;
        bool ok = false;
        const long long cb = (long long)target * (target + 1) * (target + 2) / 6;
        if (cb <= 3LL * n - 2)
        {
            N = n;
            TWn = (3 * n) / 64 + 2;
            AWn = n / 64 + 1;
            PWn = (2 * n) / 64 + 2;
            g_found = false;
            minspan[0] = 0;
            for (int rr = 1; rr <= target; ++rr)
            {
                int mm = minspan[rr - 1] < 1 ? 1 : minspan[rr - 1];
                while (mm < n && ftab[mm] < rr) ++mm;
                minspan[rr] = mm;
            }
            if (target == 1)
            {
                g_found = true; g_out[0] = 1;
            }
            else if (target == 2)
            {
                g_found = true; g_out[0] = 1; g_out[1] = N;   // any 2-set is B3
            }
            else
            {
                g_next = 2;
                // m1 <= N+1-mr (reflection, see worker) and the middles
                // m1..mr are themselves a B3 set, so mr >= m1+minspan[r]-1
                // with r = target-2. Hence 2*m1 <= N+2-minspan[target-2].
                const int x2max = std::min(N + 1 - minspan[target - 1],
                                           (N + 2 - minspan[target - 2]) / 2);
                {
                    std::vector<std::jthread> pool;
                    pool.reserve(NUM_THREADS);
                    for (unsigned t = 0; t < NUM_THREADS; ++t)
                        pool.emplace_back(worker, x2max);
                }                                    // jthreads join here
            }
            ok = g_found.load();
        }
        if (ok)
        {
            prevk = target;
            witlen = target;
            std::memcpy(wit, g_out, witlen * sizeof(int));
        }
        ftab[n] = prevk;
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << std::format("{} {} {:.6f} {} :", n, prevk, dt, (long long)g_nodes);
        for (int i = 0; i < witlen; ++i) std::cout << ' ' << wit[i];
        std::cout << '\n' << std::flush;
    }
    return 0;
}