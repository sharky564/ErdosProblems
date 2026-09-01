import heapq

def generate_complement():
    seq = [1, 2]
    last_term = 2
    pq = [(3, 1)]
    
    while True:
        while pq[0][0] <= last_term:
            val, end_idx = heapq.heappop(pq)
            next_term_in_sum = seq[end_idx + 1]
            new_val = val + next_term_in_sum
            new_end_idx = end_idx + 1
            
            heapq.heappush(pq, (new_val, new_end_idx))
            
        next_term = pq[0][0]
        if next_term > last_term + 1:
            for missing in range(last_term + 1, next_term):
                yield missing

        seq.append(next_term)
        last_term = next_term
        new_stream_val = seq[-2] + seq[-1]
        heapq.heappush(pq, (new_stream_val, len(seq) - 1))

def generate_and_output(n_complement_terms):
    gen = generate_complement()
    complement_terms = []
    
    print(f"Generating first {n_complement_terms} terms of the complement...")
    
    for n in range(1, n_complement_terms + 1):
        complement_terms.append(next(gen))
        if n % 100 == 0:
            with open("b048973.txt", 'a') as f:
                f.write(''.join(map(lambda t: f'{t[0]} {t[1]}\n', enumerate(complement_terms[n - 100:], n - 99))))

if __name__ == "__main__":
    generate_and_output(10_000)