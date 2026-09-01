from ortools.sat.python import cp_model
import time
from math import floor, ceil

'''
x + y | xy
x = ka(a + b)
y = kb(a + b)
k >= 1, a < b coprime
x, y <= N
for fixed k, 
a(a + b) <= N // k
b(a + b) <= N // k
a + b > 2a
2a^2 < N // k
a < sqrt(N // (2k))

for fixed a, N, # of nums < N coprime to a?
N/a phi(a)
num of b = (N/a - 1) phi(a)

total num of sols <= sum k = 1 to N/2 sum a = 1 to sqrt(N // (2k)) (N/a - 1) phi(a)
'''


def get_conflicts(N):
    '''
    a < b <= N
    2a < a + b <= a + N
    2a < d <= a + n
    2a < target/i <= a + n
    target/2a > i >= target/(a+n)
    '''
    conflicts = []
    
    for a in range(1, N + 1):
        target = a * a
        for i in range(ceil(target / (N + a)), floor(target / (2 * a)) + 1):
            if target % i == 0:
                divisor = target // i
                b = divisor - a
                if a != b:
                    conflicts.append((a, b))
                            
    return conflicts

def solve(N, conflicts):
    model = cp_model.CpModel()
    x = [model.NewBoolVar(f'x{i}') for i in range(N + 1)]
    model.Maximize(sum(x[1:]))
    for t in conflicts:
        model.AddBoolOr([x[i].Not() for i in t])
        
    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    
    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        return [i for i in range(1, N+1) if solver.Value(x[i])]
    return []


def construct_greedy(N):
    output = [1, 2]
    for i in range(3, N + 1):
        for j in output:
            if (i * j) % (i + j) == 0:
                break
        else:
            output.append(i)
    return output


n = 1
while True:
    # t_start1 = time.perf_counter()
    # conflicts = get_conflicts(n)
    # t_end1 = time.perf_counter()
    # t_start2 = time.perf_counter()
    # output = solve(n, conflicts)
    # t_end2 = time.perf_counter()
    # with open("output.txt", "a") as f:
    #     print(n, len(output), file=f)
    # with open("analysis2.txt", "a") as f:
    #     print(n, len(output), len(output) / n, f'{t_end1 - t_start1:.12f}s', f'{t_end2 - t_start2:.12f}s', file=f)
    greedy = construct_greedy(n)
    # complement = [i for i in range(1, n + 1) if i not in greedy]
    # print(output)
    print(n, len(greedy), len(greedy) / n, sep=' ', end='\n')
    # print(n, len(output), len(output) / n, f'{t_end1 - t_start1:.12f}s', f'{t_end2 - t_start2:.12f}s')
    # print(output)
    # if n > 100:
    #     break
    n += 1
# for n in range(4000, 5000, 100):
#     output = solve(n, get_bad_pairs(n))
#     print(n, len(output), len(output) / n)
# n = 20
# output = solve_extras(n, get_bad_pairs(n), [])
# print(n)
# print(get_bad_pairs(n))
# print(n, len(output), output)
# n = 1
# while True:
#     t_start1 = time.perf_counter()
#     conflicts = get_bad_pairs(n)
#     t_end1 = time.perf_counter()
#     t_start2 = time.perf_counter()
#     output = solve(n, conflicts)
#     t_end2 = time.perf_counter()
#     print(n, len(output), len(output) / n, f'{t_end1 - t_start1:.12f}s', f'{t_end2 - t_start2:.12f}s')
#     n *= 2