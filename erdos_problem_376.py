import time
import numpy as np
from numba import njit, int8

MAX_POWER = 240
LIMIT_5 = 2
LIMIT_7 = 3

@njit(cache=True)
def precompute_powers_digits(base, max_k, width):
    out = np.zeros((max_k + 1, width), dtype=np.int8)
    out[0, 0] = 1
    for k in range(1, max_k + 1):
        carry = 0
        for i in range(width):
            val = out[k-1, i] * 3 + carry
            if val >= base:
                out[k, i] = val % base
                carry = val // base
            else:
                out[k, i] = val
                carry = 0
    return out

@njit(cache=True)
def precompute_sums_digits(base, max_k, width):
    out = np.zeros((max_k + 2, width), dtype=np.int8)
    for k in range(1, max_k + 2):
        carry = 0
        val = out[k-1, 0] * 3 + 1
        if val >= base:
            out[k, 0] = val % base
            carry = val // base
        else:
            out[k, 0] = val
        for i in range(1, width):
            if carry == 0 and out[k-1, i] == 0:
                pass
            
            val = out[k-1, i] * 3 + carry
            if val >= base:
                out[k, i] = val % base
                carry = val // base
            else:
                out[k, i] = val
                carry = 0
    return out

    
def to_digits(n, base, size):
    digits = np.zeros(size, dtype=np.int8)
    temp = n
    for i in range(size):
        if temp == 0:
            break
        digits[i] = temp % base
        temp //= base
    return digits

@njit(cache=True)
def add_arrays_into(a, b, base, out):
    size = len(a)
    carry = 0
    for i in range(size):
        val = a[i] + b[i] + carry
        if val >= base:
            out[i] = val - base
            carry = 1
        else:
            out[i] = val
            carry = 0

@njit(cache=True)
def is_less_equal(a, b):
    for i in range(len(a) - 1, -1, -1):
        if a[i] < b[i]:
            return True
        if a[i] > b[i]:
            return False
    return True

@njit(cache=True)
def get_next_valid_inplace(digits, limit):
    size = len(digits)
    violation_idx = -1
    for i in range(size - 1, -1, -1):
        if digits[i] > limit:
            violation_idx = i
            break
    if violation_idx == -1:
        return True
    pivot = -1
    for i in range(violation_idx + 1, size):
        if digits[i] < limit:
            pivot = i
            break
    if pivot == -1:
        return False
    digits[pivot] += 1
    for i in range(pivot):
        digits[i] = 0
    return True

@njit(cache=True)
def solve_numba(max_pow_idx, pow3_5, rem_5, pow3_7, rem_7):
    depth = max_pow_idx + 2
    width_5 = pow3_5.shape[1]
    width_7 = pow3_7.shape[1]

    stack_k = np.zeros(depth, dtype=np.int32)
    stack_val5 = np.zeros((depth, width_5), dtype=np.int8)
    stack_val7 = np.zeros((depth, width_7), dtype=np.int8)
    stack_sol = np.zeros((depth, max_pow_idx + 1), dtype=np.int8)

    stack_ptr = 0
    stack_k[0] = max_pow_idx

    found_solutions = []

    temp_next_5 = np.zeros(width_5, dtype=np.int8)
    temp_next_7 = np.zeros(width_7, dtype=np.int8)
    temp_check_5 = np.zeros(width_5, dtype=np.int8)
    temp_check_7 = np.zeros(width_7, dtype=np.int8)
    
    while stack_ptr >= 0:
        k = stack_k[stack_ptr]
        curr_5 = stack_val5[stack_ptr].copy()
        curr_7 = stack_val7[stack_ptr].copy()
        curr_sol = stack_sol[stack_ptr].copy()
        stack_ptr -= 1

        if k < 0:
            found_solutions.append(curr_sol)
            continue

        add_arrays_into(curr_5, pow3_5[k], 5, temp_next_5)
        add_arrays_into(temp_next_5, rem_5[k], 5, temp_check_5)
        cand_5 = temp_next_5.copy()

        if get_next_valid_inplace(cand_5, LIMIT_5) and is_less_equal(cand_5, temp_check_5):
            add_arrays_into(curr_7, pow3_7[k], 7, temp_next_7)
            add_arrays_into(temp_next_7, rem_7[k], 7, temp_check_7)
            cand_7 = temp_next_7.copy()

            if get_next_valid_inplace(cand_7, LIMIT_7) and is_less_equal(cand_7, temp_check_7):
                stack_ptr += 1
                stack_k[stack_ptr] = k - 1
                stack_val5[stack_ptr][:] = temp_next_5[:]
                stack_val7[stack_ptr][:] = temp_next_7[:]
                stack_sol[stack_ptr][:] = curr_sol[:]
                stack_sol[stack_ptr][k] = 1
        
        add_arrays_into(curr_5, rem_5[k], 5, temp_check_5)
        cand_5 = curr_5.copy()

        if get_next_valid_inplace(cand_5, LIMIT_5) and is_less_equal(cand_5, temp_check_5):
            add_arrays_into(curr_7, rem_7[k], 7, temp_check_7)
            cand_7 = curr_7.copy()

            if get_next_valid_inplace(cand_7, LIMIT_7) and is_less_equal(cand_7, temp_check_7):
                stack_ptr += 1
                stack_k[stack_ptr] = k - 1
                stack_val5[stack_ptr][:] = curr_5[:]
                stack_val7[stack_ptr][:] = curr_7[:]
                stack_sol[stack_ptr][:] = curr_sol[:]
                stack_sol[stack_ptr][k] = 0

    return found_solutions


def solve_exact_fast(max_power_input=100):
    print(f"Initializing for N=3^{max_power_input}...")
    size_5 = int(max_power_input * 0.70) + 20 
    size_7 = int(max_power_input * 0.60) + 20

    start_prep = time.time()

    p3_5 = precompute_powers_digits(5, max_power_input, size_5)
    p3_7 = precompute_powers_digits(7, max_power_input, size_7)

    r5 = precompute_sums_digits(5, max_power_input, size_5)
    r7 = precompute_sums_digits(7, max_power_input, size_7)
    
    print(f"Precomputation time: {time.time() - start_prep:.4f}s")

    print("Starting compiled search...")

    start_time = time.time()
    results_masks = solve_numba(max_power_input - 1, p3_5, r5, p3_7, r7)
    duration = time.time() - start_time

    print(f"Search complete in {duration:.4f}s. Solutions found: {len(results_masks)}")

    print("Reconstructing integers...")
    final_ints = []
    py_powers = np.array([3**k for k in range(max_power_input + 1)], dtype=object)
    
    for mask in results_masks:
        subset_powers = py_powers[:len(mask)]
        val = np.sum(subset_powers[mask == 1])
        final_ints.append(val)
        
    final_ints.sort()
    
    filename = "b030979_fast.txt"
    print(f"Writing to {filename}...")
    with open(filename, 'w') as f:
        for i, s in enumerate(final_ints, 1):
            print(f"{i} {s}", file=f)
    print("Done.")

if __name__ == "__main__":
    solve_exact_fast(MAX_POWER)