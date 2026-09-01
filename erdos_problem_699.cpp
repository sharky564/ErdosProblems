// ============================================================================
// erdos699.cpp — fast-path scanner for Erdős problem #699   (C++23)
//
//   Is it true that for every 1 <= i < j <= n/2 there is a prime p >= i
//   with p | gcd( C(n,i), C(n,j) ) ?
//
// The fast path is a digit-jump coverage walker that never materialises
// per-prime supports or bitmaps.  For each i it walks the candidate j upward;
// whenever some qualifying prime p divides C(n,j) (Lucas), it jumps j directly
// to the next k with k ⪯ n digit-wise in base p (the next Lucas *non*-divisible
// point).  A weak counterexample is exactly a j at which no qualifying prime
// bumps the walker.  Per-row cost is O(polylog n) instead of O(n) bitmap work.
//
// Supporting machinery:
//   * Segmented-window factorisation: each worker factorises only the window
//     (prev_prime(lo), hi) it needs, sieving with base primes up to sqrt(nmax).
//     Memory O(sqrt(nmax) + block), so n can go far past 2^32 (all uint64_t).
//   * prev_prime via deterministic Miller–Rabin + in-window primality.
//   * Multithreading with std::jthread + std::stop_token: workers pull blocks
//     from an atomic counter (dynamic load balancing); a shared stop_source
//     implements --stop-on-find; per-thread scratch, zero shared hot-path writes.
//
// Build (no -pthread flag needed):
//   g++ -O3 -march=native -std=c++23 erdos699.cpp -o erdos699
//
// Usage:
//   ./erdos699 --selftest
//   ./erdos699 --bench
//   ./erdos699 --nmin 4 --nmax 1000000000 --threads 8
// ============================================================================
#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <format>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using u32 = uint32_t;
using u64 = uint64_t;
using u128 = unsigned __int128;

inline constexpr u64 U64_MAX = std::numeric_limits<u64>::max();

// ---------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------

template <class... Args>
static void eprint(std::format_string<Args...> fmt, Args&&... args) {
    std::fputs(std::format(fmt, std::forward<Args>(args)...).c_str(), stderr);
}

template <class... Args>
static void oprint(std::format_string<Args...> fmt, Args&&... args) {
    std::fputs(std::format(fmt, std::forward<Args>(args)...).c_str(), stdout);
}

[[nodiscard]] static constexpr u64 isqrt_u64(u64 x) {
    if (x == 0) return 0;
    u64 r = (u64)std::sqrt((double)x);
    while (r > 0 && (u128)r * r > x) --r;
    while ((u128)(r + 1) * (r + 1) <= x) ++r;
    return r;
}

[[nodiscard]] static u64 now_micros() {
    using namespace std::chrono;
    return (u64)duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------
// Deterministic Miller–Rabin for u64 + prev_prime
// ---------------------------------------------------------------------------

[[nodiscard]] static constexpr u64 mulmod(u64 a, u64 b, u64 m) { return (u64)((u128)a * b % m); }

[[nodiscard]] static constexpr u64 powmod(u64 a, u64 e, u64 m) {
    u64 r = 1 % m;
    a %= m;
    while (e) {
        if (e & 1) r = mulmod(r, a, m);
        a = mulmod(a, a, m);
        e >>= 1;
    }
    return r;
}

[[nodiscard]] static constexpr bool is_prime_u64(u64 n) {
    if (n < 2) return false;
    constexpr u64 bases[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 p : bases)
        if (n % p == 0) return n == p;
    u64 d = n - 1;
    int s = std::countr_zero(d);
    d >>= s;
    for (u64 a : bases) {
        u64 x = powmod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; ++r) {
            x = mulmod(x, x, n);
            if (x == n - 1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}

/// Largest prime <= n (0 if none).
[[nodiscard]] static constexpr u64 prev_prime_u64(u64 n) {
    for (u64 m = n; m >= 2; --m)
        if (is_prime_u64(m)) return m;
    return 0;
}

// ---------------------------------------------------------------------------
// Sieves
// ---------------------------------------------------------------------------

[[nodiscard]] static std::vector<u64> primes_up_to(u64 limit) {
    std::vector<u64> primes;
    if (limit < 2) return primes;
    std::vector<uint8_t> sieve((size_t)limit + 1, 1);
    sieve[0] = sieve[1] = 0;
    for (u64 p = 2; p * p <= limit; ++p)
        if (sieve[(size_t)p])
            for (u64 m = p * p; m <= limit; m += p) sieve[(size_t)m] = 0;
    for (u64 i = 2; i <= limit; ++i)
        if (sieve[(size_t)i]) primes.push_back(i);
    return primes;
}

// Smallest-prime-factor table — used only by the self-tests as a cheap,
// independent factor source for small ranges.
[[nodiscard]] static std::vector<u32> smallest_prime_factors(u32 limit) {
    std::vector<u32> spf((size_t)limit + 1, 0);
    if (limit < 2) return spf;
    for (u32 p = 2; p <= limit; ++p) {
        if (spf[p] == 0) {
            spf[p] = p;
            if ((u64)p * p <= limit)
                for (u64 m = (u64)p * p; m <= limit; m += p)
                    if (spf[(size_t)m] == 0) spf[(size_t)m] = p;
        }
    }
    return spf;
}

// ---------------------------------------------------------------------------
// Lucas / Legendre divisibility
// ---------------------------------------------------------------------------

/// True iff p | C(n,k)  (Lucas: false exactly when k ⪯ n digit-wise in base p).
[[nodiscard]] static constexpr bool lucas_divides(u64 n, u64 k, u64 p) {
    while (n > 0 || k > 0) {
        if (k % p > n % p) return true;
        n /= p;
        k /= p;
    }
    return false;
}

[[nodiscard]] static constexpr u64 legendre_valuation(u64 n, u64 p) {
    u64 t = 0;
    while (n) { n /= p; t += n; }
    return t;
}

/// v_p( C(n,k) ) via Legendre.
[[nodiscard]] static constexpr u64 binom_valuation(u64 n, u64 k, u64 p) {
    return legendre_valuation(n, p) - legendre_valuation(k, p) - legendre_valuation(n - k, p);
}

// ---------------------------------------------------------------------------
// Records
// ---------------------------------------------------------------------------

struct PrimePower {
    u64 p;
    u64 exp;
    bool operator==(const PrimePower&) const = default;
};

struct PairRecord {
    u64 i = 0, j = 0;
    std::vector<u64> shared_primes_geq_i;
    std::vector<PrimePower> gcd_factorization;
};

// ---------------------------------------------------------------------------
// Factor sources: segmented window (production) or SPF table (tests)
// ---------------------------------------------------------------------------

struct FactorSource {
    virtual ~FactorSource() = default;
    /// Distinct prime factors of t, as a view valid until the next call /
    /// window rebuild.  `scratch` may or may not be used as backing storage.
    [[nodiscard]] virtual std::span<const u64> distinct_primes(u64 t,
                                                               std::vector<u64>& scratch) const = 0;
};

/// Fully factorises every integer in [wlo, whi] with one segmented sieve pass.
struct WindowFactors {
    u64 wlo = 0, whi = 0;
    std::vector<std::vector<u64>> facs;
    std::vector<u64> rem;

    void build(u64 lo, u64 hi, std::span<const u64> base_primes) {
        wlo = lo;
        whi = hi;
        size_t W = (size_t)(hi - lo + 1);
        if (facs.size() < W) facs.resize(W);
        for (size_t t = 0; t < W; ++t) facs[t].clear();
        rem.resize(W);
        for (size_t t = 0; t < W; ++t) rem[t] = lo + (u64)t;
        for (u64 p : base_primes) {
            if (p * p > hi) break;
            u64 m = ((lo + p - 1) / p) * p;
            for (; m <= hi; m += p) {
                size_t idx = (size_t)(m - lo);
                facs[idx].push_back(p);
                u64& r = rem[idx];
                do r /= p; while (r % p == 0);
            }
        }
        for (size_t t = 0; t < W; ++t)
            if (rem[t] > 1) facs[t].push_back(rem[t]); // leftover cofactor > sqrt(hi) is prime
    }

    [[nodiscard]] bool is_prime(u64 v) const {
        const auto& f = facs[(size_t)(v - wlo)];
        return f.size() == 1 && f[0] == v;
    }
};

struct WindowFactorSource final : FactorSource {
    const WindowFactors* w = nullptr;
    [[nodiscard]] std::span<const u64> distinct_primes(u64 t,
                                                       std::vector<u64>&) const override {
        return w->facs[(size_t)(t - w->wlo)]; // zero-copy view into the sieve
    }
};

// Test-only factor source backed by an SPF table.
struct SpfFactorSource final : FactorSource {
    const std::vector<u32>* spf;
    explicit SpfFactorSource(const std::vector<u32>& s) : spf(&s) {}
    [[nodiscard]] std::span<const u64> distinct_primes(u64 t,
                                                       std::vector<u64>& scratch) const override {
        scratch.clear();
        u32 x = (u32)t;
        while (x > 1) {
            u32 p = (*spf)[x];
            if (p == 0) p = x;
            scratch.push_back(p);
            while (x % p == 0) x /= p;
        }
        return scratch;
    }
};

// ---------------------------------------------------------------------------
// FAST PATH: digit-jump coverage walker
// ---------------------------------------------------------------------------
//
// Lucas: p !| C(n,k)  <=>  every base-p digit of k is <= the matching digit
// of n ("k ⪯ n").  So the set { k : p | C(n,k) } is the complement of the
// digit-dominated set, and "jump past the divisible run containing j" is
// exactly "smallest k >= j with k ⪯ n in base p" — computable in O(log_p n).

/// Smallest k >= j with k ⪯ n digit-wise in base p; U64_MAX if none (j > n).
[[nodiscard]] static u64 next_nondivisible(u64 n, u64 p, u64 j, std::vector<u64>& dn,
                                           std::vector<u64>& dj) {
    if (j > n) return U64_MAX;
    dn.clear();
    dj.clear();
    for (u64 x = n; x; x /= p) dn.push_back(x % p);
    for (u64 x = j; x; x /= p) dj.push_back(x % p);
    dj.resize(dn.size(), 0);
    int L = (int)dn.size();
    int t = -1; // most significant violated digit
    for (int u = L - 1; u >= 0; --u) {
        if (dj[u] > dn[u]) { t = u; break; }
    }
    if (t < 0) return j; // j itself is non-divisible
    int s = -1; // least significant raisable digit above the violation
    for (int u = t + 1; u < L; ++u) {
        if (dj[u] < dn[u]) { s = u; break; }
    }
    if (s < 0) return U64_MAX; // cannot happen for j <= n (k = n always works)
    u128 k = 0, pw = 1;
    for (int u = 0; u < L; ++u) {
        u64 d = (u < s) ? 0 : (u == s ? dj[u] + 1 : dj[u]);
        k += (u128)d * pw;
        pw *= p;
    }
    return k > (u128)U64_MAX ? U64_MAX : (u64)k;
}

/// Walker outcome: value = first j in (i, max_i] no qualifying prime covers
/// (nullopt if the whole range is covered); error = jump guard exceeded.
struct GuardTripped {};
using WalkResult = std::expected<std::optional<u64>, GuardTripped>;

[[nodiscard]] static WalkResult walk_first_uncovered(u64 n, u64 max_i, u64 i,
                                                     std::span<const u64> q_primes,
                                                     std::vector<u64>& dn, std::vector<u64>& dj,
                                                     u64& bumps, u64 guard) {
    u64 j = i + 1;
    if (j > max_i) return std::optional<u64>{};
    while (true) {
        bool bumped = false;
        for (u64 p : q_primes) {
            if (lucas_divides(n, j, p)) {
                j = next_nondivisible(n, p, j, dn, dj);
                ++bumps;
                bumped = true;
                if (j > max_i) return std::optional<u64>{};
            }
        }
        if (!bumped) return std::optional<u64>{j};
        if (bumps > guard) return std::unexpected(GuardTripped{});
    }
}

struct FastScratch {
    std::vector<u64> primes_desc; // primes in play, sorted descending
    std::vector<u64> nmods;       // n % p, aligned with primes_desc
    std::vector<u64> q_primes;    // qualifying primes for the current i
    std::vector<u64> tf;          // term-factor scratch
    std::vector<u64> dn, dj;      // digit scratch
};

struct FastRowResult {
    std::optional<PairRecord> ce;
    u64 bumps = 0;
    bool unresolved = false; // guard tripped even after retry — rerun by hand
};

[[nodiscard]] static FastRowResult scan_row_fast(u64 n, u64 prev_prime, const FactorSource& fs,
                                                 FastScratch& S, u64 guard_first = 1u << 20,
                                                 u64 guard_retry = 1ull << 26) {
    FastRowResult res;
    u64 max_i = n / 2;
    if (max_i == 0) return res;
    u64 gap = prev_prime == 0 ? n : n - prev_prime;
    u64 i_limit = std::min(max_i, gap);
    if (i_limit == 0) return res;

    S.primes_desc.clear();
    S.nmods.clear();

    for (u64 i = 1; i <= i_limit; ++i) {
        u64 term = n - i + 1;
        for (u64 p : fs.distinct_primes(term, S.tf)) {
            auto it = std::ranges::lower_bound(S.primes_desc, p, std::ranges::greater{});
            if (it != S.primes_desc.end() && *it == p) continue;
            size_t pos = (size_t)(it - S.primes_desc.begin());
            S.primes_desc.insert(it, p);
            S.nmods.insert(S.nmods.begin() + (ptrdiff_t)pos, n % p);
        }
        if (i >= max_i) continue; // no j in (i, max_i]

        // Qualifying primes: p >= i and p | C(n,i).
        S.q_primes.clear();
        for (auto [p, nmod] : std::views::zip(S.primes_desc, S.nmods)) {
            if (p < i) break; // descending order
            bool divides = (i < p) ? (i > nmod) // single base-p digit
                                   : lucas_divides(n, i, p);
            if (divides) S.q_primes.push_back(p);
        }

        u64 bumps_before = res.bumps;
        WalkResult walked =
            walk_first_uncovered(n, max_i, i, S.q_primes, S.dn, S.dj, res.bumps, guard_first);
        if (!walked) { // extremely fragmented union — retry with a huge guard
            res.bumps = bumps_before;
            walked = walk_first_uncovered(n, max_i, i, S.q_primes, S.dn, S.dj, res.bumps, guard_retry);
            if (!walked) {
                res.unresolved = true;
                return res;
            }
        }
        if (std::optional<u64> j = *walked) {
            PairRecord pr;
            pr.i = i;
            pr.j = *j;
            for (u64 p : S.primes_desc) {
                if (lucas_divides(n, i, p) && lucas_divides(n, *j, p)) {
                    if (p >= i) pr.shared_primes_geq_i.push_back(p);
                    u64 exp = std::min(binom_valuation(n, i, p), binom_valuation(n, *j, p));
                    if (exp > 0) pr.gcd_factorization.push_back({p, exp});
                }
            }
            std::ranges::sort(pr.shared_primes_geq_i);
            std::ranges::sort(pr.gcd_factorization, {}, &PrimePower::p);
            res.ce = std::move(pr);
            return res;
        }
    }
    return res;
}

// ---------------------------------------------------------------------------
// JSON output (counterexamples only)
// ---------------------------------------------------------------------------

static void json_pair(std::string& s, const PairRecord& pr) {
    std::format_to(std::back_inserter(s), "{{\"i\":{},\"j\":{},\"shared_primes_geq_i\":[", pr.i, pr.j);
    for (size_t t = 0; t < pr.shared_primes_geq_i.size(); ++t)
        std::format_to(std::back_inserter(s), "{}{}", t ? "," : "", pr.shared_primes_geq_i[t]);
    s += ']';
    if (!pr.gcd_factorization.empty()) {
        s += ",\"gcd_factorization\":[";
        for (size_t t = 0; t < pr.gcd_factorization.size(); ++t)
            std::format_to(std::back_inserter(s), "{}{{\"p\":{},\"exp\":{}}}", t ? "," : "",
                           pr.gcd_factorization[t].p, pr.gcd_factorization[t].exp);
        s += ']';
    }
    s += '}';
}

// ---------------------------------------------------------------------------
// Parallel driver (std::jthread + std::stop_token)
// ---------------------------------------------------------------------------

struct Options {
    u64 nmin = 4;
    u64 nmax = 0;
    unsigned threads = std::thread::hardware_concurrency();
    u64 block = 1ull << 16;
    std::string out_path;
    bool stop_on_find = true;
    u64 progress_blocks = 64;
};

struct SharedState {
    const Options* opt = nullptr;
    std::vector<u64> base_primes;
    u64 nmin = 0, nmax = 0, num_blocks = 0;
    std::atomic<u64> next_block{0};
    std::atomic<u64> rows_done{0};
    std::atomic<u64> blocks_done{0};
    std::atomic<u64> ce_count{0};
    std::atomic<u64> unresolved{0};
    std::atomic<u64> total_bumps{0};
    std::atomic<u64> max_bumps_row{0};
    std::mutex io;
    std::ofstream outf;
    u64 t0 = 0;
    std::vector<std::pair<u64, PairRecord>> counterexamples; // guarded by io
};

static void atomic_max(std::atomic<u64>& a, u64 v) {
    u64 cur = a.load(std::memory_order_relaxed);
    while (v > cur && !a.compare_exchange_weak(cur, v)) {}
}

static void report_counterexample(SharedState& sh, u64 n, const PairRecord& pr) {
    std::string line = std::format("{{\"n\":{},\"weak_counterexample\":", n);
    json_pair(line, pr);
    line += "}\n";
    std::scoped_lock g(sh.io);
    sh.counterexamples.emplace_back(n, pr);
    eprint("\n*** WEAK COUNTEREXAMPLE FOUND *** n={} i={} j={}\n", n, pr.i, pr.j);
    std::fputs(line.c_str(), stdout);
    std::fflush(stdout);
    if (sh.outf.is_open()) { sh.outf << line; sh.outf.flush(); }
}

static void worker(SharedState& sh, std::stop_token stok, std::stop_source ssrc) {
    const Options& o = *sh.opt;
    WindowFactors win;
    WindowFactorSource fs;
    fs.w = &win;
    FastScratch scratch;

    while (!stok.stop_requested()) {
        u64 b = sh.next_block.fetch_add(1, std::memory_order_relaxed);
        if (b >= sh.num_blocks) break;
        u64 lo = sh.nmin + b * o.block;
        u64 hi = std::min(sh.nmax + 1, lo + o.block);

        u64 seed = prev_prime_u64(lo - 1); // lo >= 4 so lo-1 >= 3, seed >= 3
        win.build(seed + 1, hi - 1, sh.base_primes);

        u64 prev = seed;
        u64 row_bumps_max = 0;

        for (u64 n = lo; n < hi; ++n) {
            if (win.is_prime(n)) prev = n;
            FastRowResult r = scan_row_fast(n, prev, fs, scratch);
            sh.total_bumps.fetch_add(r.bumps, std::memory_order_relaxed);
            row_bumps_max = std::max(row_bumps_max, r.bumps);
            if (r.unresolved) {
                sh.unresolved.fetch_add(1);
                std::scoped_lock g(sh.io);
                eprint("!! walker guard exceeded at n={} — inspect this n by hand\n", n);
            }
            if (r.ce) {
                report_counterexample(sh, n, *r.ce);
                sh.ce_count.fetch_add(1);
                if (o.stop_on_find) ssrc.request_stop();
            }
            if (stok.stop_requested()) break;
        }

        atomic_max(sh.max_bumps_row, row_bumps_max);
        sh.rows_done.fetch_add(hi - lo, std::memory_order_relaxed);
        u64 done = sh.blocks_done.fetch_add(1) + 1;

        if (done % o.progress_blocks == 0) {
            u64 rows = sh.rows_done.load(std::memory_order_relaxed);
            double secs = (double)(now_micros() - sh.t0) / 1e6;
            double rate = rows / std::max(secs, 1e-9);
            u64 total_rows = sh.nmax - sh.nmin + 1;
            double eta = rate > 0 ? (double)(total_rows - rows) / rate : 0.0;
            std::scoped_lock g(sh.io);
            eprint("progress: {}/{} blocks, {} rows, {:.0f} rows/s, ETA {:.1f} min\n", done,
                   sh.num_blocks, rows, rate, eta / 60.0);
        }
    }
}

[[nodiscard]] static int run_scan(const Options& opt_in) {
    Options opt = opt_in;
    if (opt.nmin < 4) opt.nmin = 4; // n <= 3 has no pairs i < j <= n/2
    if (opt.nmax < opt.nmin) {
        eprint("error: need --nmin <= --nmax (and --nmax set)\n");
        return 2;
    }
    if (opt.nmax > (1ull << 62)) {
        eprint("error: nmax capped at 2^62\n");
        return 2;
    }
    if (opt.threads < 1) opt.threads = 1;

    SharedState sh;
    sh.opt = &opt;
    sh.nmin = opt.nmin;
    sh.nmax = opt.nmax;
    sh.num_blocks = (opt.nmax - opt.nmin) / opt.block + 1;
    sh.t0 = now_micros();

    u64 base_limit = isqrt_u64(opt.nmax) + 1;
    eprint("sieving base primes up to {} ...\n", base_limit);
    sh.base_primes = primes_up_to(base_limit);
    eprint("{} base primes; scanning n in [{}, {}] with {} threads (fast mode)\n",
           sh.base_primes.size(), opt.nmin, opt.nmax, opt.threads);

    if (!opt.out_path.empty()) {
        sh.outf.open(opt.out_path);
        if (!sh.outf.is_open()) {
            eprint("error: cannot open {}\n", opt.out_path);
            return 2;
        }
    }

    {
        std::stop_source stopper; // shared stop signal for --stop-on-find
        std::vector<std::jthread> pool;
        pool.reserve(opt.threads);
        for (unsigned t = 0; t < opt.threads; ++t)
            pool.emplace_back([&sh, tok = stopper.get_token(), stopper]() mutable {
                worker(sh, tok, stopper);
            });
    } // jthreads join automatically here

    double secs = (double)(now_micros() - sh.t0) / 1e6;
    u64 rows = sh.rows_done.load();
    eprint("\ndone: {} rows in {:.2f}s ({:.0f} rows/s)\n", rows, secs, rows / std::max(secs, 1e-9));
    eprint("walker: {} total jumps, max {} jumps in one row\n", sh.total_bumps.load(),
           sh.max_bumps_row.load());
    u64 ce = sh.ce_count.load();
    u64 unresolved = sh.unresolved.load();
    if (ce) eprint("*** {} WEAK COUNTEREXAMPLE(S) FOUND — see stdout ***\n", ce);
    else eprint("no weak counterexamples found.\n");
    if (unresolved)
        eprint("!! {} unresolved rows (walker guard) — inspect those by hand\n", unresolved);
    return unresolved ? 4 : (ce ? 3 : 0);
}

// ---------------------------------------------------------------------------
// Benchmark harness
// ---------------------------------------------------------------------------
//
// Measures the single-threaded fast-path hot loop across n-magnitude regimes.
// Setup (base sieve + window factorisation) is done once per scenario and
// reported separately; only the scan loop is timed, warmed up once and then
// repeated so we can report min and median ns/row.  Threading scale-out is a
// property of the driver, not the hot path, so it is left to real --threads
// runs; this harness isolates per-row cost for optimisation work.

struct BenchScenario {
    std::string_view name;
    u64 lo;
    u64 count;
};

struct BenchResult {
    double build_ms = 0;
    double ns_row_min = 0;
    double ns_row_med = 0;
    double mrows_per_s = 0;
    double bumps_per_row = 0;
    u64 unresolved = 0;
};

// Time one scenario. Returns the measured result; `scan_pass` is run WARMUP+TRIALS times.
[[nodiscard]] static BenchResult bench_scenario(const BenchScenario& sc, int warmup, int trials) {
    u64 lo = sc.lo, hi = sc.lo + sc.count;
    std::vector<u64> base = primes_up_to(isqrt_u64(hi) + 1);
    u64 seed = prev_prime_u64(lo - 1);

    WindowFactors win;
    u64 b0 = now_micros();
    win.build(seed + 1, hi - 1, base);
    BenchResult r;
    r.build_ms = (double)(now_micros() - b0) / 1e3;

    WindowFactorSource fs;
    fs.w = &win;
    FastScratch scratch;

    // One full scan of the range. Deterministic, so re-running only re-times it.
    auto scan_pass = [&](u64& out_bumps, u64& out_unres) {
        u64 prev = seed, bumps = 0, unres = 0;
        for (u64 n = lo; n < hi; ++n) {
            if (win.is_prime(n)) prev = n;
            FastRowResult res = scan_row_fast(n, prev, fs, scratch);
            bumps += res.bumps;
            if (res.unresolved) ++unres;
        }
        out_bumps = bumps;
        out_unres = unres;
    };

    u64 bumps = 0, unres = 0;
    for (int w = 0; w < warmup; ++w) scan_pass(bumps, unres);

    std::vector<double> ns_row;
    ns_row.reserve((size_t)trials);
    for (int t = 0; t < trials; ++t) {
        u64 t0 = now_micros();
        u64 b = 0, u = 0;
        scan_pass(b, u);
        u64 dt = now_micros() - t0;
        ns_row.push_back((double)dt * 1000.0 / (double)sc.count);
    }
    std::ranges::sort(ns_row);
    r.ns_row_min = ns_row.front();
    r.ns_row_med = ns_row[ns_row.size() / 2];
    r.mrows_per_s = r.ns_row_med > 0 ? 1000.0 / r.ns_row_med : 0.0;
    r.bumps_per_row = (double)bumps / (double)sc.count;
    r.unresolved = unres;
    return r;
}

[[nodiscard]] static int run_bench() {
    constexpr int WARMUP = 1;
    constexpr int TRIALS = 3;
    // Row counts shrink as n grows: the walker's jump count (hence per-row
    // cost) rises steeply with n, so a fixed row count would make the high-n
    // tiers dominate the suite. Each tier is sized to run in a few seconds.
    // n~1e12 is past 2^32, exercising the full 64-bit path. Beyond ~1e13 the
    // walker starts hitting the retry guard (unresolved rows) and the base
    // sieve dominates; probe that with a real --nmax run rather than here.
    static const BenchScenario scenarios[] = {
        {"n~1e4",  4ull,                 40000},
        {"n~1e6",  1'000'000ull,         20000},
        {"n~1e9",  1'000'000'000ull,     5000},
        {"n~1e12", 1'000'000'000'000ull, 500},
    };

    eprint("fast-path bench: single-threaded, {} warmup + {} timed trials per scenario\n", WARMUP,
           TRIALS);
    oprint("{:<8} {:>20} {:>8} {:>10} {:>11} {:>11} {:>9} {:>11} {:>6}\n", "scenario", "n_start",
           "rows", "build_ms", "ns/row_min", "ns/row_med", "Mrows/s", "bumps/row", "unres");
    oprint("{}\n", std::string(99, '-'));
    std::fflush(stdout);

    for (const auto& sc : scenarios) {
        eprint("  running {} ({} rows) ...\n", sc.name, sc.count);
        BenchResult r = bench_scenario(sc, WARMUP, TRIALS);
        oprint("{:<8} {:>20} {:>8} {:>10.2f} {:>11.1f} {:>11.1f} {:>9.2f} {:>11.1f} {:>6}\n",
               sc.name, sc.lo, sc.count, r.build_ms, r.ns_row_min, r.ns_row_med, r.mrows_per_s,
               r.bumps_per_row, r.unresolved);
        std::fflush(stdout);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Self-tests: pin every kept component to independent brute force.
// ---------------------------------------------------------------------------

#define CHECK(cond, ...)                                                                          \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            eprint("    FAIL {}:{}: ", __FILE__, __LINE__);                                       \
            eprint(__VA_ARGS__);                                                                  \
            eprint("\n");                                                                         \
            return false;                                                                         \
        }                                                                                         \
    } while (0)

[[nodiscard]] static bool t_primes_match_known_small_values() {
    auto primes = primes_up_to(30);
    std::vector<u64> want = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29};
    CHECK(primes == want, "primes_up_to(30) mismatch");
    return true;
}

[[nodiscard]] static bool t_miller_rabin_matches_sieve() {
    u64 lim = 200000;
    auto primes = primes_up_to(lim);
    std::vector<uint8_t> is(lim + 1, 0);
    for (u64 p : primes) is[(size_t)p] = 1;
    for (u64 x = 0; x <= lim; ++x)
        CHECK(is_prime_u64(x) == (bool)is[(size_t)x], "MR mismatch at {}", x);
    CHECK(prev_prime_u64(1000000) == 999983, "prev_prime(1e6)");
    return true;
}

// The digit-jump primitive: smallest non-divisible k >= j, with no holes skipped.
[[nodiscard]] static bool t_next_nondivisible_matches_brute() {
    std::vector<u64> dn, dj;
    std::mt19937_64 rng(12345);
    std::vector<u64> ns;
    for (u64 n = 4; n <= 300; ++n) ns.push_back(n);
    for (int t = 0; t < 40; ++t) ns.push_back((rng() % 1000000000000ull) + 1000);
    auto small_primes = primes_up_to(60);
    for (u64 n : ns) {
        std::vector<u64> ps(small_primes.begin(), small_primes.end());
        ps.push_back(97);
        ps.push_back(1009);
        for (u64 p : ps) {
            if (p > n) continue;
            u64 jmax = std::min<u64>(n, 400);
            for (u64 j = 1; j <= jmax; ++j) {
                u64 got = next_nondivisible(n, p, j, dn, dj);
                CHECK(got >= j, "result below j");
                if (got <= n)
                    CHECK(!lucas_divides(n, got, p), "result divisible n={} p={} j={}", n, p, j);
                u64 cap = std::min(got, j + 100000);
                for (u64 k = j; k < cap; ++k)
                    CHECK(lucas_divides(n, k, p), "skipped a hole n={} p={} j={} k={}", n, p, j, k);
            }
        }
    }
    return true;
}

// The walker: first uncovered j per (n, i), walker vs brute scan.
[[nodiscard]] static bool t_walker_matches_brute() {
    u32 lim = 1200;
    auto spf = smallest_prime_factors(lim);
    SpfFactorSource fs(spf);
    std::vector<u64> tf, dn, dj;
    for (u64 n = 4; n <= 500; ++n) {
        u64 max_i = n / 2;
        u64 prev = prev_prime_u64(n);
        u64 gap = prev ? n - prev : n;
        u64 i_limit = std::min(max_i, gap);
        std::vector<u64> primes_desc;
        for (u64 i = 1; i <= i_limit; ++i) {
            for (u64 p : fs.distinct_primes(n - i + 1, tf)) {
                auto it = std::ranges::lower_bound(primes_desc, p, std::ranges::greater{});
                if (it == primes_desc.end() || *it != p) primes_desc.insert(it, p);
            }
            if (i >= max_i) continue;
            std::vector<u64> Q;
            for (u64 p : primes_desc) {
                if (p < i) break;
                if (lucas_divides(n, i, p)) Q.push_back(p);
            }
            std::optional<u64> brute;
            for (u64 j = i + 1; j <= max_i; ++j) {
                bool covered = std::ranges::any_of(Q, [&](u64 p) { return lucas_divides(n, j, p); });
                if (!covered) { brute = j; break; }
            }
            u64 bumps = 0;
            WalkResult walked = walk_first_uncovered(n, max_i, i, Q, dn, dj, bumps, 1u << 22);
            CHECK(walked.has_value(), "guard tripped n={} i={}", n, i);
            CHECK(*walked == brute, "walker mismatch n={} i={}", n, i);
        }
    }
    return true;
}

// End-to-end: scan_row_fast vs a full, unrestricted O(n^2 pi(n)) brute force.
// Independent ground truth — no gap cut, no supports, no walker.
[[nodiscard]] static bool t_fast_matches_full_bruteforce() {
    u32 lim = 300;
    auto spf = smallest_prime_factors(lim);
    SpfFactorSource fs(spf);
    auto primes = primes_up_to(lim);
    FastScratch scratch;
    for (u64 n = 4; n <= 250; ++n) {
        u64 max_i = n / 2;
        std::optional<std::pair<u64, u64>> brute;
        for (u64 i = 1; i < max_i && !brute; ++i) {
            for (u64 j = i + 1; j <= max_i; ++j) {
                bool ok = false;
                for (u64 p : primes) {
                    if (p > n) break;
                    if (p < i) continue;
                    if (lucas_divides(n, i, p) && lucas_divides(n, j, p)) { ok = true; break; }
                }
                if (!ok) { brute = {{i, j}}; break; }
            }
        }
        FastRowResult row = scan_row_fast(n, prev_prime_u64(n), fs, scratch);
        CHECK(!row.unresolved, "fast unresolved at n={}", n);
        CHECK(brute.has_value() == row.ce.has_value(), "bruteforce presence mismatch at n={}", n);
        if (brute)
            CHECK(brute->first == row.ce->i && brute->second == row.ce->j,
                  "bruteforce pair mismatch at n={}", n);
    }
    return true;
}

// The segmented window factorizer vs independent trial division.
[[nodiscard]] static bool t_window_factorizer() {
    auto base = primes_up_to(isqrt_u64(1200000) + 1);
    WindowFactors win;
    win.build(999000, 1002000, base);
    for (u64 v = 999000; v <= 1002000; ++v) {
        std::vector<u64> want;
        u64 x = v;
        for (u64 d = 2; d * d <= x; ++d)
            if (x % d == 0) {
                want.push_back(d);
                while (x % d == 0) x /= d;
            }
        if (x > 1) want.push_back(x);
        std::vector<u64> got = win.facs[(size_t)(v - win.wlo)];
        std::ranges::sort(got);
        CHECK(got == want, "window factor mismatch at {}", v);
        CHECK(win.is_prime(v) == is_prime_u64(v), "window primality mismatch at {}", v);
    }
    return true;
}

// The driver's factor path: fast scan via the window must equal fast scan via
// SPF, and the in-window prev-prime tracking must equal prev_prime_u64.
[[nodiscard]] static bool t_block_driver_equivalence() {
    u32 lim = 60000;
    auto spf = smallest_prime_factors(lim);
    SpfFactorSource sfs(spf);
    auto base = primes_up_to(isqrt_u64(lim) + 1);
    u64 lo = 50000, hi = 51000;
    u64 seed = prev_prime_u64(lo - 1);
    WindowFactors win;
    win.build(seed + 1, hi - 1, base);
    WindowFactorSource wfs;
    wfs.w = &win;
    FastScratch sa, sb;
    u64 prev = seed;
    for (u64 n = lo; n < hi; ++n) {
        if (win.is_prime(n)) prev = n;
        CHECK(prev == prev_prime_u64(n), "prev mismatch at {}", n);
        FastRowResult a = scan_row_fast(n, prev, wfs, sa);
        FastRowResult b = scan_row_fast(n, prev_prime_u64(n), sfs, sb);
        CHECK(a.ce.has_value() == b.ce.has_value(), "window/spf presence mismatch at {}", n);
        if (a.ce)
            CHECK(a.ce->i == b.ce->i && a.ce->j == b.ce->j, "window/spf pair mismatch at {}", n);
    }
    return true;
}

[[nodiscard]] static bool run_selftests() {
    struct T {
        std::string_view name;
        bool (*fn)();
    };
    constexpr T tests[] = {
        {"primes_match_known_small_values", t_primes_match_known_small_values},
        {"miller_rabin_matches_sieve", t_miller_rabin_matches_sieve},
        {"next_nondivisible_matches_brute", t_next_nondivisible_matches_brute},
        {"walker_matches_brute", t_walker_matches_brute},
        {"fast_matches_full_bruteforce", t_fast_matches_full_bruteforce},
        {"window_factorizer", t_window_factorizer},
        {"block_driver_equivalence", t_block_driver_equivalence},
    };
    bool all = true;
    for (const auto& t : tests) {
        u64 t0 = now_micros();
        bool ok = t.fn();
        eprint("{:<40} {} ({:.2f}s)\n", t.name, ok ? "ok" : "FAILED",
               (double)(now_micros() - t0) / 1e6);
        all &= ok;
    }
    eprint("{}", all ? "\nall self-tests passed\n" : "\nSELF-TESTS FAILED\n");
    return all;
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

static void usage(std::string_view argv0) {
    eprint(
        "usage: {} [--selftest | --bench]\n"
        "       {} --nmin A --nmax B [options]\n"
        "options:\n"
        "  --threads T     worker threads (default: hardware)\n"
        "  --block B       n's per work unit (default 65536)\n"
        "  --out FILE      JSONL output for counterexamples\n"
        "  --no-stop       keep scanning after a counterexample is found\n"
        "  --progress K    print progress every K blocks (default 64)\n",
        argv0, argv0);
}

[[nodiscard]] static u64 parse_u64_or_die(std::string_view what, std::string_view s) {
    u64 v{};
    auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || p != s.data() + s.size()) {
        eprint("bad value for {}: {}\n", what, s);
        std::exit(2);
    }
    return v;
}

int main(int argc, char** argv) {
    Options o;
    bool selftest = false, bench = false;
    std::vector<std::string_view> args(argv + 1, argv + argc);
    for (size_t a = 0; a < args.size(); ++a) {
        std::string_view s = args[a];
        auto need = [&](std::string_view what) -> std::string_view {
            if (a + 1 >= args.size()) {
                eprint("missing value for {}\n", what);
                std::exit(2);
            }
            return args[++a];
        };
        if (s == "--selftest") selftest = true;
        else if (s == "--bench") bench = true;
        else if (s == "--nmin") o.nmin = parse_u64_or_die(s, need(s));
        else if (s == "--nmax") o.nmax = parse_u64_or_die(s, need(s));
        else if (s == "--threads") o.threads = (unsigned)parse_u64_or_die(s, need(s));
        else if (s == "--block") o.block = parse_u64_or_die(s, need(s));
        else if (s == "--out") o.out_path = need(s);
        else if (s == "--no-stop") o.stop_on_find = false;
        else if (s == "--progress") o.progress_blocks = parse_u64_or_die(s, need(s));
        else {
            usage(argv[0]);
            return 2;
        }
    }
    if (selftest) return run_selftests() ? 0 : 1;
    if (bench) return run_bench();
    if (o.nmax == 0) {
        usage(argv[0]);
        return 2;
    }
    if (o.threads == 0) o.threads = 8;
    return run_scan(o);
}