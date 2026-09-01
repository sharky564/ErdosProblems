import sys
import time
import numpy as np
from numba import njit

@njit
def solve_for_n(n):
    low = (n * n + 4 * n - 3) // (4 * n - 2)
    limit = low
    
    while True:
        pos_counts = np.zeros(2 * n, dtype=np.int32)
        neg_counts = np.zeros(2 * n, dtype=np.int32)
        X = np.zeros(n, dtype=np.int32)
        Y = np.zeros(n, dtype=np.int32)
        
        X[0] = 1
        
        stack_i = np.empty(2 * n + 1, dtype=np.int32)
        stack_cX = np.empty(2 * n + 1, dtype=np.int32)
        stack_cY = np.empty(2 * n + 1, dtype=np.int32)
        stack_state = np.empty(2 * n + 1, dtype=np.int32)
        stack_placed_X = np.empty(2 * n + 1, dtype=np.bool_)
        stack_placed_Y = np.empty(2 * n + 1, dtype=np.bool_)
        
        head = 0
        stack_i[head] = 2
        stack_cX[head] = 1
        stack_cY[head] = 0
        stack_state[head] = 0
        stack_placed_X[head] = False
        stack_placed_Y[head] = False
        
        found = False
        
        while head >= 0:
            i = stack_i[head]
            cX = stack_cX[head]
            cY = stack_cY[head]
            state = stack_state[head]
            
            if i > 2 * n:
                found = True
                break
                
            if state == 0:
                rem = 2 * n - i + 1
                if cX + rem < n or cY + rem < n:
                    head -= 1
                    continue
                    
                stack_state[head] = 1
                
                if cX < n:
                    can_place = True
                    for k in range(cY):
                        if pos_counts[i - Y[k]] == limit:
                            can_place = False
                            break
                    if can_place:
                        for k in range(cY):
                            pos_counts[i - Y[k]] += 1
                        X[cX] = i
                        stack_placed_X[head] = True
                        
                        head += 1
                        stack_i[head] = i + 1
                        stack_cX[head] = cX + 1
                        stack_cY[head] = cY
                        stack_state[head] = 0
                        stack_placed_X[head] = False
                        stack_placed_Y[head] = False
                        continue
            
            if stack_state[head] == 1:
                if stack_placed_X[head]:
                    for k in range(cY):
                        pos_counts[i - Y[k]] -= 1
                    stack_placed_X[head] = False
                
                stack_state[head] = 2
                
                if cY < n:
                    can_place = True
                    for k in range(cX):
                        if neg_counts[i - X[k]] == limit:
                            can_place = False
                            break
                    if can_place:
                        for k in range(cX):
                            neg_counts[i - X[k]] += 1
                        Y[cY] = i
                        stack_placed_Y[head] = True
                        
                        head += 1
                        stack_i[head] = i + 1
                        stack_cX[head] = cX
                        stack_cY[head] = cY + 1
                        stack_state[head] = 0
                        stack_placed_X[head] = False
                        stack_placed_Y[head] = False
                        continue
                        
            if stack_state[head] == 2:
                if stack_placed_Y[head]:
                    for k in range(cX):
                        neg_counts[i - X[k]] -= 1
                    stack_placed_Y[head] = False
                
                head -= 1

        if found:
            return limit, X, Y
            
        limit += 1
        print(f"Increasing limit to {limit}")

def main():

    print("  n | Min Max Difference Count | Compute Time")
    print("-" * 50)
    
    for n in range(1, 31):
        start = time.perf_counter()
        
        limit, X, Y = solve_for_n(n)
        
        elapsed = time.perf_counter() - start
        
        print(f"{n:>3} | {limit:>24} | {elapsed:10.5f}s")
        print(f"      X: {list(map(int, X))}")
        print(f"      Y: {list(map(int, Y))}")
        print("-" * 50)
        sys.stdout.flush()

if __name__ == '__main__':
    main()