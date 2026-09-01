import sympy
from sympy import symbols, simplify, Matrix, ZZ
from sympy.polys.matrices import DomainMatrix
import itertools
import math

# def solve_for_family():
#     a = symbols('a', integer=True, positive=True)
#     def R(expr):
#         return 2 * (2 * expr + 1) / (expr + 1)
    
#     print("Searching for parametric families...")
    
#     forms = []
#     for m in [1, 2, 3, 5]:
#         for c in range(-2, 4):
#             forms.append(m*a + c)

#     seen_solutions = set()

#     for nums in itertools.combinations_with_replacement(forms, 2):
#         for den in forms:
            
#             P = simplify(R(nums[0]) * R(nums[1]) / R(den))
#             numerator = P - 2
#             denominator = 4 - P
#             if denominator == 0:
#                 continue
            
#             z = simplify(numerator / denominator)
#             if z.is_polynomial(a):
                
#                 u, v = nums
#                 w = den
                
#                 lhs = [u+1, v+1, w, z]
#                 rhs = [u, v, w+1, z+1]
#                 for x in list(lhs):
#                     if x in rhs:
#                         lhs.remove(x)
#                         rhs.remove(x)
                
#                 lhs_final = sorted(lhs, key=lambda x: str(x))
#                 rhs_final = sorted(rhs, key=lambda x: str(x))
                
#                 sol_str = str((lhs_final, rhs_final))
#                 if sol_str not in seen_solutions:
#                     seen_solutions.add(sol_str)
#                     print("\n--- Family Found ---")
#                     print(f"LHS Indices: {lhs_final}")
#                     print(f"RHS Indices: {rhs_final}")
#                     print(f"Generator: z = {z}")

# # solve_for_family()

# def C(k):
#     fac_k = 1
#     fac_2k = 1
#     for i in range(1, k + 1):
#         fac_k *= i
#         fac_2k *= k + i
#     return fac_2k // fac_k

# def output(LHS, RHS, sols):
#     for x in list(LHS):
#         if x in RHS:
#             RHS.remove(x)
#             LHS.remove(x)
#     if LHS and len(set(LHS)) == len(LHS) and len(set(RHS)) == len(RHS):
#         LHS = tuple(sorted(LHS))
#         RHS = tuple(sorted(RHS))
#         if LHS > RHS:
#             LHS, RHS = RHS, LHS
#         print(LHS, RHS)
#         sols.append((LHS, RHS))
#             # sols.add((LHS, RHS))

# # for a in range(1, 11):
# #     for b in range(2 * a + 1):
# #         if ((2 * a + 1) * (4 * a + 3)) % (2 * b + 1) == 0:
# #             LHS = [a, 2 * a + 1 - b, 2 * a + 2, ((2 * a + 1) * (4 * a + 3)) // (2 * b + 1) - (2 * a + 2)]
# #             RHS = [a + 1, 2 * a - b, 2 * a + 1, ((2 * a + 1) * (4 * a + 3)) // (2 * b + 1) - (2 * a + 1)]
# #             output((a, b), LHS, RHS)

# sols1 = []
# for a in range(1, 101):
#     for b in range(1, 101):
#         if (2 * a * b - 1) % (3 * b - 2) == 0:
#             LHS = [a - 1, 2 * a - 2, a * b, (2 * a * b - 1) // (3 * b - 2)]
#             RHS = [a, 2 * a - 1, a * b - 1, (2 * a * b - 1) // (3 * b - 2) - 1]
#             if all(x <= 40 for x in LHS + RHS):
#                 output(LHS, RHS, sols1)

# sols2 = []
# for u in range(1, 11):
#     for k in range(-11, 11):
#         b = 2 * u + 1
#         a = 3 * u ** 2 - 4 * u + k * (6 * u + 1)
#         if a >= 1:
#             LHS = [a - 1, 2 * a - 2, a * b, (2 * a * b - 1) // (3 * b - 2)]
#             RHS = [a, 2 * a - 1, a * b - 1, (2 * a * b - 1) // (3 * b - 2) - 1]
#             if all(x <= 40 for x in LHS + RHS):
#                 output(LHS, RHS, sols2)
  

# # sols = set(sorted(sols))
# # for x, y in sols:
# #     print(x, y)

all_sols = {}

def get_prime_factors_vector(k, primes):
    """Vector of prime exponents for binomial(2k, k)."""
    def legendre_exp(n, p):
        c = 0
        while n > 0:
            c += n // p
            n //= p
        return c

    vec = []
    for p in primes:
        # Exponent in C(k) is Exp((2k)!) - 2*Exp(k!)
        e = legendre_exp(2*k, p) - 2 * legendre_exp(k, p)
        vec.append(e)
    return vec

def find_all_solutions(max_k=60, combination_depth=3):
    print(f"--- Searching up to k={max_k} ---")
    
    # 1. Setup Matrix
    primes = list(sympy.primerange(1, 2 * max_k + 1))
    print(f"1. Building Matrix ({len(primes)} primes x {max_k} integers)...")
    
    matrix_cols = []
    for k in range(1, max_k + 1):
        matrix_cols.append(get_prime_factors_vector(k, primes))
    
    M = Matrix(matrix_cols).T
    
    # 2. Nullspace
    print("2. Calculating Nullspace...")
    nullspace_basis = M.nullspace()
    dim = len(nullspace_basis)
    print(f"   Dimension: {dim}")
    
    if dim == 0: return

    # 3. LLL Reduction
    print("3. Running LLL Reduction...")
    B = Matrix.hstack(*nullspace_basis)
    dm = DomainMatrix.from_Matrix(B.T, domain=ZZ)
    reduced_dm = dm.lll()
    reduced_basis = reduced_dm.to_Matrix().T
    
    # Convert basis to efficient Python lists for heavy iteration
    # basis_vectors is a list of lists: [[v1_1, v1_2...], [v2_1, v2_2...]]
    basis_vectors = []
    for i in range(reduced_basis.cols):
        basis_vectors.append([int(x) for x in reduced_basis.col(i)])
        
    print(f"4. Searching linear combinations (Depth 1 to {combination_depth})...")
    
    found_hashes = set() # To avoid duplicates
    solutions_count = 0
    
    # Helper to check a vector
    def check_vector(vec):
        global all_sols
        # We want entries to be -1, 0, or 1
        # Set arithmetic is fast
        unique = set(vec) - {0}
        if not unique: return False # Zero vector
        if not unique.issubset({-1, 1}): return False
        
        # We found one!
        lhs = []
        rhs = []
        for idx, val in enumerate(vec):
            k = idx + 1
            if val == 1: lhs.append(k)
            elif val == -1: rhs.append(k)
            
        # Create a canonical string to deduplicate (LHS vs RHS order doesn't matter)
        # We store min(lhs, rhs) first to handle side-swapping
        s_lhs = tuple(sorted(lhs))
        s_rhs = tuple(sorted(rhs))
        if s_lhs > s_rhs: s_lhs, s_rhs = s_rhs, s_lhs
        sol_hash = (s_lhs, s_rhs)
        
        if sol_hash in found_hashes: return False
        found_hashes.add(sol_hash)
        # print(list(s_lhs), list(s_rhs))
        m = len(s_lhs)
        n = len(s_rhs)
        if m > n:
            all_sols[(n, m)] = all_sols.get((n, m), []) + [(s_rhs, s_lhs)]
        else:
            all_sols[(m, n)] = all_sols.get((m, n), []) + [(s_lhs, s_rhs)]
        return True

    # ---------------------------------------------------------
    # The Combinatorial Search
    # ---------------------------------------------------------
    
    # Depth 1: Check basis vectors themselves
    print("   Checking Depth 1...")
    for v in basis_vectors:
        if check_vector(v): solutions_count += 1

    # Depth 2+: Check combinations
    # We loop through combinations of indices
    num_basis = len(basis_vectors)
    indices = range(num_basis)
    
    for r in range(2, combination_depth + 1):
        print(f"   Checking Depth {r}...")
        # Get r indices from the basis
        for idx_set in itertools.combinations(indices, r):
            selected_vecs = [basis_vectors[i] for i in idx_set]
            
            # For each vector, it can be +1 or -1
            # We fix the first one to +1 to avoid checking v and -v
            for signs in itertools.product([1, -1], repeat=r-1):
                full_signs = (1,) + signs
                
                # Compute linear combination
                # vec = sum( s*v )
                # Zip is faster than numpy for small lists often
                final_vec = [0] * max_k
                valid_candidate = True
                
                # Element-wise addition
                for i in range(max_k):
                    val = 0
                    for v_idx, s in zip(range(r), full_signs):
                        val += s * selected_vecs[v_idx][i]
                    
                    # Optimization: Fail early if value exceeds range
                    if abs(val) > 1:
                        valid_candidate = False
                        break
                    final_vec[i] = val
                
                if valid_candidate:
                    if check_vector(final_vec): solutions_count += 1

    print(f"Total Solutions Found: {solutions_count}")


def generate_family_1(a, b):
    """
    Generates Family 1 for parameters a, b.
    Returns (m_set, n_set) or None if parameters result in non-integers.
    """
    # Denominator check
    denom = 2 * b + 1
    if denom == 0: return None
    
    num = (2 * a + 1) * (4 * a + 3)
    if num % denom != 0: return None
    
    big_term = num // denom
    z_m = big_term - (2 * a + 2)
    z_n = big_term - (2 * a + 1)
    
    m = tuple(sorted({a, 2*a - b + 1, 2*a + 2, z_m}))
    n = tuple(sorted({a + 1, 2*a - b, 2*a + 1, z_n}))
    
    # Filter out negative numbers (invalid for binomials generally in this context)
    if any(x < 1 for x in m) or any(x < 1 for x in n): return None
    if m > n:
        m, n = n, m
    return m, n

def generate_family_2(a, b):
    """
    Generates Family 2 for parameters a, b.
    """
    denom = 3 * b - 2
    if denom == 0: return None
    
    num = 2 * a * b - 1
    if num % denom != 0: return None
    
    val = num // denom
    
    m = tuple(sorted({a - 1, 2*a - 2, a*b, val}))
    n = tuple(sorted({a, 2*a - 1, a*b - 1, val - 1}))
    
    if any(x < 1 for x in m) or any(x < 1 for x in n): return None
    if m > n:
        m, n = n, m
    return m, n

# ---------------------------------------------------------
# 2. Classification Logic
# ---------------------------------------------------------

def check_is_family_1(m_set, n_set):
    # Heuristic: Iterate through m_set assuming one element is 'a'.
    # In Family 1, 'a' is in M and 'a+1' is in N.
    for a in sorted(m_set + n_set):
        # In Family 1, (2a - b) is in N.
        # So b = 2a - y for some y in N.
        for y in sorted(m_set + n_set):
            b = 2*a - y
            # Generate and check
            res = generate_family_1(a, b)
            if res:
                fam_m, fam_n = res
                if fam_m == m_set and fam_n == n_set:
                    return f"Family 1 (a={a}, b={b})"
    return None

def check_is_family_2(m_set, n_set):
    # In Family 2, (a-1) is in M, (a) is in N.
    # So a = x + 1 for some x in M.
    for a in sorted(m_set + n_set):
        # In Family 2, a*b is in M.
        # So b = x / a for some x in M.
        for x in sorted(m_set + n_set):
            if x % a == 0:
                b = x // a
                res = generate_family_2(a, b)
                if res:
                    fam_m, fam_n = res
                    if fam_m == m_set and fam_n == n_set:
                        return f"Family 2 (a={a}, b={b})"
    return None

def check_composite(m_set, n_set):
    """
    Checks if the solution can be split into two smaller valid solutions.
    """
    m_list = sorted(list(m_set))
    n_list = sorted(list(n_set))
    
    # We only check proper subsets of M
    for r in range(1, len(m_list)):
        for sub_m in itertools.combinations(m_list, r):
            # Calculate Product of sub_m
            prod_m = 1
            for x in sub_m: prod_m *= math.comb(2*x, x)
            
            # Search for matching subset in N
            # Optimization: only check subsets of N with roughly same count? 
            # Not necessarily, 2 terms can balance 1 term.
            
            for k in range(1, len(n_list)):
                for sub_n in itertools.combinations(n_list, k):
                    prod_n = 1
                    for y in sub_n: prod_n *= math.comb(2*y, y)
                    
                    if prod_m == prod_n:
                        # Ensure the remainder is also a solution (it must be mathematically, but good to return)
                        rem_m = set(m_list) - set(sub_m)
                        rem_n = set(n_list) - set(sub_n)
                        return (set(sub_m), set(sub_n)), (rem_m, rem_n)
    return None

# ---------------------------------------------------------
# 3. Main Processor
# ---------------------------------------------------------

def classify_solutions(solutions):
    with open("erdos_problem_397_2.txt", 'w') as f:
        print(f"{'Solution':<40} | {'Classification':<30}", file=f)
        print("-" * 80, file=f)
        
        for m, n in solutions:
            m_set, n_set = tuple(sorted(set(m))), tuple(sorted(set(n)))
            if m_set > n_set:
                m_set, n_set = n_set, m_set
            sol_str = f"m={sorted(list(m))}, n={sorted(list(n))}"
            
            # 1. Check Decomposability
            comp = check_composite(m_set, n_set)
            if comp:
                sub1, sub2 = comp
                # Format nicely
                print(f"{sol_str:<40} | Composite!", file=f)
                print(f"{' ':<40}   -> {sorted(list(sub1[0]))} vs {sorted(list(sub1[1]))}", file=f)
                print(f"{' ':<40}   -> {sorted(list(sub2[0]))} vs {sorted(list(sub2[1]))}", file=f)
                print("-" * 80)
                continue
                
            # 2. Check Families
            fam1 = check_is_family_1(m_set, n_set)
            fam2 = check_is_family_2(m_set, n_set)
            if fam1 and fam2:
                print(f"{sol_str:<40} | {fam1} AND {fam2}", file=f)
                print("-" * 80, file=f)
                continue

            if fam1:
                print(f"{sol_str:<40} | {fam1}", file=f)
                print("-" * 80, file=f)
                continue
            
            if fam2:
                print(f"{sol_str:<40} | {fam2}", file=f)
                print("-" * 80, file=f)
                continue
                
            # 4. Unclassified
            print(f"{sol_str:<40} | ** NEW / UNCLASSIFIED **", file=f)
            print("-" * 80, file=f)


# Increasing max_k helps find larger families
# Increasing combination_depth finds solutions hidden deeper in the lattice
find_all_solutions(max_k=100, combination_depth=4)
# with open("erdos_problem_397.txt") as f:
#     for key, value in sorted(all_sols.items(), key=lambda t: sum(t[0])):
#         print(key, file=f)
#         for x, y in sorted(value, key=lambda t: max(*t[0], *t[1])):
#             # added_string = ""
#             # if key == (4, 4):
#             #     added_string = "NEW"
#             #     if (x, y) in sols1:
#             #         added_string = "Previously found in Family 1"
#             #     elif (x, y) in sols2:
#             #         added_string = "Previously found in Family 2"
#             print(x, y, f'{sum(key) / max(*x, *y):.2f}', file=f)
#         print('\n', file=f)
# print(list(filter(lambda t: len(t[0]) == 4 and len(t[1]) == 4, sum(all_sols.values(), []))))
classify_solutions(sorted(all_sols[(4, 4)]))
# classify_solutions([
#     ((10, 13, 25, 38), (11, 12, 24, 39)), 
#     ((13, 25, 38, 10), (12, 24, 39, 11))
# ])
