import math

def solve_min_max_representation(n):
    """
    Finds non-negative integers x, y, z such that n = x^2 + y^2 - z^2,
    minimizing M = max(x^2, y^2, z^2).
    
    Returns:
        tuple: (x, y, z, M) corresponding to the optimal representation.
    """
    best_M = float('inf')
    best_sol = None
    z = 0
    while True:
        z2 = z * z
        S = n + z2
        lower_bound_M = (S + 1) // 2
        if z2 > lower_bound_M:
            lower_bound_M = z2
        if lower_bound_M >= best_M:
            break
        if S % 4 != 3:
            start_x = math.isqrt(S // 2)
            if start_x * start_x * 2 < S:
                start_x += 1
            limit_val = S
            if best_M != float('inf'):
                limit_val = min(S, best_M - 1)
            limit_x = math.isqrt(limit_val)
            for x in range(start_x, limit_x + 1):
                y2 = S - x*x
                y = math.isqrt(y2)
                if y*y == y2:
                    current_M = x*x 
                    if z2 > current_M:
                        current_M = z2
                    if current_M < best_M:
                        best_M = current_M
                        best_sol = (x, y, z)
                    break
        z += 1
    return best_sol + (best_M,)

# with open('output.txt', 'w') as f: 
#     for n in range(1, 1000001):
#         print(n, solve_min_max_representation(n)[3] / n, file=f)

def f(n):
    if n % 100000 == 0:
        print(n, end='\r')
    return (n, solve_min_max_representation(n)[3] / n)
data = [f(n) for n in range(1, 1000001)]
limsup = [data[-1]]
m = data[-1][1]
for i, x in data[::-1]:
    if m < x:
        m = x
        limsup.append((i, m))
limsup = limsup[::-1]
with open('output.txt', 'w') as f:
    print('\n'.join(f'{i} {x}' for i, x in limsup), file=f)
