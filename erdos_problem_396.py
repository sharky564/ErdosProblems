import numpy as np
from numba import njit

@njit(cache=True)
def get_primes(limit):
    """Generates primes up to `limit` using a fast bit-sieve."""
    sieve = np.ones(limit + 1, dtype=np.bool_)
    sieve[0] = sieve[1] = False
    for i in range(2, int(limit**0.5) + 1):
        if sieve[i]:
            sieve[i*i::i] = False
    return np.nonzero(sieve)[0]

@njit(cache=True)
def exact_check_fast(n, k, primes):
    """
    Exact verification invoked ONLY for surviving sequence candidates.
    Complexity is effectively O(k) dynamically.
    Safe against 64-bit integer overflows.
    """
    for i in range(k + 1):
        m = n - i
        for p in primes:
            if p * p > m:
                if m > 1:
                    # m is a remaining prime factor
                    nu_prod = 0
                    nu_comb = 0
                    power = m
                    while True:
                        v_n = n // power
                        nu_prod += v_n - (n - k - 1) // power
                        nu_comb += (2 * n) // power - 2 * v_n
                        if power > (2 * n) // m:
                            break
                        power *= m
                    if nu_prod > nu_comb:
                        return False
                break

            if m % p == 0:
                nu_prod = 0
                nu_comb = 0
                power = p
                while True:
                    v_n = n // power
                    nu_prod += v_n - (n - k - 1) // power
                    nu_comb += (2 * n) // power - 2 * v_n
                    if power > (2 * n) // p:
                        break
                    power *= p
                if nu_prod > nu_comb:
                    return False

                while m % p == 0:
                    m //= p

    return True

@njit(cache=True)
def _solve_k(k, primes):
    chunk_size = 5000000
    L = 1

    while True:
        # Shift R boundary intentionally to perfectly align sequence overlap duplicates chunk-to-chunk
        R = L + chunk_size + k - 1
        valid = np.ones(R - L + 1, dtype=np.bool_)

        # 1. Segmented Sieve to filter prime occurrences in [L, R]
        is_prime = np.ones(R - L + 1, dtype=np.bool_)
        if L == 1:
            is_prime[0] = False

        for p in primes:
            if p * p > R:
                break
            start = p * p
            if start < L:
                start = ((L + p - 1) // p) * p
            for j in range(start - L, R - L + 1, p):
                is_prime[j] = False

        # Instantly invalidate raw primes > 2k
        for j in range(R - L + 1):
            if is_prime[j] and (L + j) > 2 * k:
                valid[j] = False

        # 2. Aggressively filter multiples c * p where c < p/2
        # REVERTED: Iterating `c` executes only ~7000 loop calls per chunk.
        max_c = int((R / 2) ** 0.5)
        for c in range(2, max_c + 1):
            min_p = max(2 * c + 1, 2 * k + 1)
            start_p_val = max(min_p, (L + c - 1) // c)
            end_p_val = R // c

            if start_p_val <= end_p_val:
                idx = np.searchsorted(primes, start_p_val)
                while idx < len(primes):
                    p = primes[idx]
                    if p > end_p_val:
                        break
                    valid[c * p - L] = False
                    idx += 1

        # 3. Filter higher exponent constraints c * p^a
        for p in primes:
            if p * p > R:
                break
            if p > 2 * k:
                q = p * p
                while q <= R:
                    # Mathematically simplified to prevent `q * q` overflow
                    max_c_q = (q - 1) // 2
                    start_c = max(1, (L + q - 1) // q)
                    end_c = min(max_c_q, R // q)
                    for c in range(start_c, end_c + 1):
                        valid[c * q - L] = False

                    if R // p < q:
                        break
                    q *= p

        # 4. Search for any surviving sequence of (k + 1) numbers using an O(1) state counter
        consecutive_valid = 0
        for i in range(R - L + 1):
            if valid[i]:
                consecutive_valid += 1
                if consecutive_valid >= k + 1:
                    n = L + i
                    if n > k:
                        # Execute exact factorial checks against the surviving candidate
                        if exact_check_fast(n, k, primes):
                            return n
            else:
                consecutive_valid = 0

        L += chunk_size

# Globally Precompute auxiliary primes limit (Allows n dynamically scaled up to ~ 10^10 effortlessly)
_GLOBAL_PRIMES = get_primes(20_000_000)

def solve(k):
    """
    Fast mathematical sieve bypassing over 99.9% evaluated permutations.
    """
    return _solve_k(k, _GLOBAL_PRIMES)

if __name__ == '__main__':
    print(exact_check_fast(2394789405254721, 15, get_primes(20_000_000)))