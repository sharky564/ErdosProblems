import sys
import numpy as np
from numba import njit

@njit(cache=True)
def subset_sum_iterative(curr_target, N_c, K, cands, suffix_sums):
    # Arrays act as the call stack
    stack_t = np.zeros((N_c + 1, K), dtype=np.int32)
    stack_state = np.zeros(N_c + 1, dtype=np.int8)
    path = np.zeros(N_c, dtype=np.bool_)

    # Initialize stack at depth 0
    for i in range(K):
        stack_t[0, i] = curr_target[i]
    stack_state[0] = 0
    idx = 0

    while idx >= 0:
        if idx == N_c:
            is_zero = True
            for i in range(K):
                if stack_t[idx, i] != 0:
                    is_zero = False
                    break
            if is_zero:
                return True, path
            idx -= 1
            continue

        state = stack_state[idx]

        # State 0: First visit (Check constraints and branch A)
        if state == 0:
            is_zero = True
            for i in range(K):
                if stack_t[idx, i] != 0:
                    is_zero = False
                    break

            if is_zero:
                # Clear remainder of the path to avoid garbage from deeper abandoned routes
                for i in range(idx, N_c):
                    path[i] = False
                return True, path

            # Pruning 1: Is our target strictly greater than suffix_sums?
            pruned = False
            for i in range(K):
                if stack_t[idx, i] > suffix_sums[idx, i]:
                    pruned = True
                    break
            if pruned:
                idx -= 1
                continue

            # Pruning 2: Can we safely subtract without going negative?
            can_use = True
            for i in range(K):
                if stack_t[idx, i] < cands[idx, i]:
                    can_use = False
                    break

            if can_use:
                stack_state[idx] = 1 # Next state prepares Branch B
                path[idx] = True
                idx += 1
                for i in range(K):
                    stack_t[idx, i] = stack_t[idx - 1, i] - cands[idx - 1, i]
                stack_state[idx] = 0
                continue
            else:
                # If we cannot use candidate, skip directly to Branch B
                stack_state[idx] = 2
                path[idx] = False
                idx += 1
                for i in range(K):
                    stack_t[idx, i] = stack_t[idx - 1, i]
                stack_state[idx] = 0
                continue

        # State 1: Returned from Branch A, moving to Branch B
        elif state == 1:
            stack_state[idx] = 2
            path[idx] = False
            idx += 1
            for i in range(K):
                stack_t[idx, i] = stack_t[idx - 1, i]
            stack_state[idx] = 0
            continue

        # State 2: Returned from Branch B, Backtracking to parent level
        elif state == 2:
            idx -= 1
            continue

    return False, path

@njit(cache=True)
def solve_numba(n, primes_arr, target_vec_arr):
    K = len(primes_arr)

    # Pre-allocating maximum potential viable subsets
    MAX_CANDS = 500000
    cands_matrix = np.zeros((MAX_CANDS, K), dtype=np.int32)
    cands_vals = np.zeros(MAX_CANDS, dtype=np.int64)
    num_cands = 0

    m = n + 1
    while True:
        temp = m
        is_valid = True

        # Fast factoring checking solely for required prime elements
        for i in range(K):
            p = primes_arr[i]
            if temp % p == 0:
                count = 0
                while temp % p == 0:
                    count += 1
                    temp //= p
                if count > target_vec_arr[i]:
                    is_valid = False
                    break
                cands_matrix[num_cands, i] = count
            else:
                cands_matrix[num_cands, i] = 0

            if temp == 1:
                for j in range(i + 1, K):
                    cands_matrix[num_cands, j] = 0
                break

        if temp > 1 or not is_valid:
            m += 1
            continue

        cands_vals[num_cands] = m

        # Check remaining exact targets
        curr_target = np.zeros(K, dtype=np.int32)
        is_zero = True
        for i in range(K):
            curr_target[i] = target_vec_arr[i] - cands_matrix[num_cands, i]
            if curr_target[i] != 0:
                is_zero = False

        if is_zero:
            ans_seq = np.zeros(1, dtype=np.int64)
            ans_seq[0] = m
            return m, ans_seq

        if num_cands > 0:
            N_c = num_cands
            cands_rev = np.zeros((N_c, K), dtype=np.int32)

            # Pack matrix backwards for descending order tests
            for i in range(N_c):
                for j in range(K):
                    cands_rev[i, j] = cands_matrix[N_c - 1 - i, j]

            suffix_sums = np.zeros((N_c, K), dtype=np.int32)
            for j in range(K):
                curr_sum = 0
                for i in range(N_c - 1, -1, -1):
                    curr_sum += cands_rev[i, j]
                    suffix_sums[i, j] = curr_sum

            found, path = subset_sum_iterative(curr_target, N_c, K, cands_rev, suffix_sums)

            # Process returned route back into chronological sequence
            if found:
                seq_len = 0
                for i in range(N_c):
                    if path[i]:
                        seq_len += 1

                ans_seq = np.zeros(seq_len + 1, dtype=np.int64)
                idx_ans = 0

                # Fetch dynamically matched candidates
                for i in range(N_c - 1, -1, -1):
                    if path[i]:
                        ans_seq[idx_ans] = cands_vals[N_c - 1 - i]
                        idx_ans += 1
                ans_seq[idx_ans] = m
                return m, ans_seq

        num_cands += 1
        m += 1

# Standard Python wrapper handling initial constraints
def get_primes(n):
    sieve = [True] * (n + 1)
    primes = []
    for p in range(2, n + 1):
        if sieve[p]:
            primes.append(p)
            for i in range(p * p, n + 1, p):
                sieve[i] = False
    return primes

def solve(n):
    if n == 0:
        return 1, [1]
    if n in (1, 2):
        return 0, []

    primes = get_primes(n)
    primes_arr = np.array(primes, dtype=np.int32)
    K = len(primes)

    target_vec = np.zeros(K, dtype=np.int32)
    for i, p in enumerate(primes):
        power = p
        while power <= n:
            target_vec[i] += n // power
            power *= p

    m, seq_arr = solve_numba(n, primes_arr, target_vec)
    return int(m), seq_arr.tolist()

if __name__ == '__main__':
    for n in range(201):
        m, seq = solve(n)
        print(f"n = {n:<3} | minimum m = {m:<8} | seq_length = {len(seq)} | seq end = ...{seq[-3:] if len(seq) >= 3 else seq}")
        with open('b193429.txt', 'a') as f:
            f.write(f'{n} {m}\n')
