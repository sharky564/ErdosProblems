import math
import time
import sys

def create_odd_sieve_bytearray(limit):
    """
    Creates a compressed Sieve of Eratosthenes using a bytearray.
    Only stores odd numbers to save 50% RAM.
    Index i represents number 2*i + 1.
    Val 1 = Prime, Val 0 = Composite.
    """
    print(f"Allocating {limit // 2 // 1024 // 1024} MB for Sieve up to {limit}...")
    start_t = time.time()
    
    # Calculate size for odd numbers only
    size = (limit // 2) + 1
    
    # Initialize bytearray: 1 means Prime (temporarily)
    # We use bytearray because it is mutable and compact (1 byte per bool)
    sieve = bytearray([1]) * size
    
    # 1 is not prime (index 0 -> 2*0+1 = 1)
    sieve[0] = 0
    
    # Sieve logic using fast slice assignment
    limit_idx = int(math.isqrt(limit) / 2) + 1
    for i in range(1, limit_idx):
        if sieve[i]:
            p = 2 * i + 1
            # Start at p*p. 
            # The index of p*p is (p*p - 1) // 2
            start_idx = (p * p - 1) // 2
            
            # Step size in indices is p (which corresponds to 2*p in numbers)
            # We explicitly replace the slice with a bytes object of zeros
            # This runs in C-speed, avoiding Python loop overhead
            if start_idx < size:
                length = (size - start_idx - 1) // p + 1
                sieve[start_idx::p] = b'\x00' * length

    end_t = time.time()
    print(f"Sieve generated in {end_t - start_t:.2f} seconds.")
    return sieve

def is_interval_composite(m, k, sieve, limit):
    """
    Checks if the interval [m, m + k - 1] consists ONLY of composite numbers.
    Returns True if valid (no primes), False if it contains a prime.
    """
    # If m is very large (beyond sieve), we assume True (or handle appropriately)
    if m + k > limit:
        return False # Out of bounds
    
    end = m + k
    
    # Check simple even numbers first (except 2)
    # But since we look for primes, we only care about odds in the sieve.
    
    # Iterate through numbers in range
    for num in range(m, end):
        if num == 2:
            return False # 2 is prime
        if num % 2 == 0:
            continue # Even numbers > 2 are composite
        
        # Check odd number against sieve
        idx = (num - 1) // 2
        if sieve[idx]: # If 1, it's prime
            return False
            
    return True

def integer_kth_root(n, k):
    """
    Returns integer floor of k-th root of n.
    """
    if n == 0: return 0
    # Initial guess using float math (fast)
    # Handle overflow for very large numbers by checking length
    try:
        x = int(n**(1/k))
    except OverflowError:
        x = 10**(len(str(n)) // k)
        
    # Refine using Newton's method
    # x_{new} = ((k-1)*x + n // x^(k-1)) // k
    for _ in range(10): # Usually converges in very few steps
        next_x = ((k - 1) * x + n // (x ** (k - 1))) // k
        if next_x >= x:
            return x
        x = next_x
    return x

def solve_large_factorials(max_k=10, limit_m2=10**9):
    """
    Searches for solutions (m1)_k1 = (m2)_k2
    up to m2 <= limit_m2.
    """
    # 1. Generate Sieve
    # We need sieve coverage slightly beyond limit to handle m2 + k2
    sieve_limit = limit_m2 + max_k + 100
    sieve = create_odd_sieve_bytearray(sieve_limit)
    
    solutions = []
    
    print(f"Starting search with m2_limit={limit_m2}...")
    search_start = time.time()

    # Iterate lengths
    for k2 in range(3, max_k):
        for k1 in range(k2 + 1, max_k):
            print(f"Solving {k1=}, {k2=}")
            # --- Estimate search bounds for m1 ---
            # We want m2 <= limit_m2.
            # Relationship: m1^k1 approx m2^k2
            # m1 approx m2^(k2/k1)
            # So m1_max approx limit_m2^(k2/k1)
            
            exponent = k2 / k1
            m1_limit = int(limit_m2 ** exponent) + 20 # buffer
            
            # Optimization: Skip small m1 that result in trivial/too small m2
            m1 = 1
            
            while m1 <= m1_limit:
                if m1 % 10_000_000 == 0:
                    print(m1, end='\r')
                # 1. Calculate P = (m1)_k1
                # Optimization: Incremental update not shown here for clarity, 
                # but direct calculation is fast enough for small m1_limit.
                p1 = 1
                for i in range(k1):
                    p1 *= (m1 + i)
                
                # 2. Find Candidate m2
                # We need m2 such that (m2)_k2 approx p1
                # m2 is approx k2-th root of p1
                m2_candidate = integer_kth_root(p1, k2)
                
                # Correction: integer_kth_root gives floor. 
                # The real root might be slightly higher or lower due to the factorial curve
                # We check m2_candidate and m2_candidate + 1 (sometimes -1 depending on approx)
                
                found_match = False
                
                # Check a small window around the root
                # Factorial (m)_k is slightly larger than m^k, so m will be slightly < root
                for offset in range(-2, 3): 
                    curr_m2 = m2_candidate + offset
                    if curr_m2 <= m1 + k1: continue # Enforce disjoint
                    if curr_m2 > limit_m2: continue

                    # 3. Fast Filter: Check "No Prime in RHS"
                    # Only do expensive product math if the interval is composite
                    if not is_interval_composite(curr_m2, k2, sieve, sieve_limit):
                        continue

                    # 4. Exact Check
                    p2 = 1
                    for i in range(k2):
                        p2 *= (curr_m2 + i)
                    
                    if p2 == p1:
                        print(f"FOUND: ({m1})_{k1} = ({curr_m2})_{k2} = {p1}")
                        solutions.append(((m1, k1), (curr_m2, k2)))
                        found_match = True
                        break
                    
                    if p2 > p1:
                        break # Monotonicity: if we exceeded p1, stop checking higher offsets
                
                m1 += 1
                
    elapsed = time.time() - search_start
    print(f"Search finished in {elapsed:.2f}s. Solutions found: {len(solutions)}")

if __name__ == "__main__":
    # Note: 10^9 limit requires ~500MB RAM for the sieve
    solve_large_factorials(max_k=10, limit_m2=10**9)