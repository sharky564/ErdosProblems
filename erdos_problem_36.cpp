#pragma GCC optimize("O3,unroll-loops")
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")

#include <vector>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <execution>
#include <atomic>
#include <array>
#include <optional>
#include <mutex>
#include <iostream>
#include <iomanip>
#include <cstdint>

int min_rem_math_sum[128][64];
int max_rem_math_sum[128][64];

void precompute_math_sums(int n) {
    for (int i = 0; i <= 2 * n + 1; ++i) {
        for (int c = 0; c <= n + 1; ++c) {
            min_rem_math_sum[i][c] = 1e9;
            max_rem_math_sum[i][c] = -1e9;
        }
    }
    min_rem_math_sum[2 * n + 1][n] = 0;
    max_rem_math_sum[2 * n + 1][n] = 0;

    for (int i = 2 * n; i >= 1; --i) {
        for (int c = 0; c <= n; ++c) {
            int min_val = 1e9;
            int max_val = -1e9;
            
            // Option 1: Put i in Y
            if (min_rem_math_sum[i + 1][c] != 1e9) {
                min_val = std::min(min_val, min_rem_math_sum[i + 1][c]);
                max_val = std::max(max_val, max_rem_math_sum[i + 1][c]);
            }
            
            // Option 2: Put i in X
            if (c + 1 <= n && min_rem_math_sum[i + 1][c + 1] != 1e9) {
                int cost = i * i - (4 * (c + 1) - 1) * i + 2 * n * n + n;
                min_val = std::min(min_val, cost + min_rem_math_sum[i + 1][c + 1]);
                max_val = std::max(max_val, cost + max_rem_math_sum[i + 1][c + 1]);
            }
            
            min_rem_math_sum[i][c] = min_val;
            max_rem_math_sum[i][c] = max_val;
        }
    }
}

struct SearchState {
    int i, cX, cY;
    int fixed_math_sum;
    int current_pair_sum;
    std::array<int8_t, 64> X{};
    std::array<int8_t, 64> Y{};
    std::array<int8_t, 128> pos_counts{};
    std::array<int8_t, 128> neg_counts{};
    std::array<int8_t, 128> C{};

    bool is_pruned(int n, int L, const std::array<int, 128>& max_cap) const {
        int rem_elements = 2 * n - i + 1;
        if (cX + rem_elements < n || cY + rem_elements < n) return true;
        
        int rem_pairs = n * n - cX * cY;
        
        int pairs_left_min = rem_pairs;
        int min_rem_pair_sum = 0;

        for (int j = 1; j < 2 * n; ++j) {
            int cap_min = max_cap[j] - C[j];
            if (cap_min > rem_elements) cap_min = rem_elements;
            
            int take_min = cap_min < pairs_left_min ? cap_min : pairs_left_min;
            min_rem_pair_sum += take_min * j;
            pairs_left_min -= take_min;
        }

        if (pairs_left_min > 0) return true;
        
        int S_total_max = fixed_math_sum + max_rem_math_sum[i][cX];
        if (S_total_max < current_pair_sum + min_rem_pair_sum) return true;

        int pairs_left_max = rem_pairs;
        int max_rem_pair_sum = 0;

        for (int j = 2 * n - 1; j >= 1; --j) {
            int cap_max = max_cap[j] - C[j];
            if (cap_max > rem_elements) cap_max = rem_elements;
            
            int take_max = cap_max < pairs_left_max ? cap_max : pairs_left_max;
            max_rem_pair_sum += take_max * j;
            pairs_left_max -= take_max;
        }
        
        int S_total_min = fixed_math_sum + min_rem_math_sum[i][cX];
        if (S_total_min > current_pair_sum + max_rem_pair_sum) return true;
        
        return false;
    }

    bool can_place_X(int L) const {
        for (int j = 0; j < cY; ++j) {
            if (pos_counts[i - Y[j]] == L) return false;
        }
        return true;
    }

    void apply_X(int n) {
        for (int j = 0; j < cY; ++j) {
            int k = i - Y[j];
            C[k]++;
            pos_counts[k]++;
            current_pair_sum += k;
        }
        X[cX++] = i;
        fixed_math_sum += i * i - (4 * cX - 1) * i + 2 * n * n + n;
        i++;
    }

    void revert_X(int n, int old_cps) {
        --i;
        fixed_math_sum -= i * i - (4 * cX - 1) * i + 2 * n * n + n;
        --cX;
        for (int j = 0; j < cY; ++j) {
            int k = i - Y[j];
            C[k]--;
            pos_counts[k]--;
        }
        current_pair_sum = old_cps;
    }

    bool can_place_Y(int L) const {
        for (int j = 0; j < cX; ++j) {
            if (neg_counts[i - X[j]] == L) return false;
        }
        return true;
    }

    void apply_Y() {
        for (int j = 0; j < cX; ++j) {
            int k = i - X[j];
            C[k]++;
            neg_counts[k]++;
            current_pair_sum += k;
        }
        Y[cY++] = i;
        i++;
    }

    void revert_Y(int old_cps) {
        --i;
        --cY;
        for (int j = 0; j < cX; ++j) {
            int k = i - X[j];
            C[k]--;
            neg_counts[k]--;
        }
        current_pair_sum = old_cps;
    }
};

int get_low_new(int n) {
    if (n <= 2) return 1;   if (n <= 4) return 2;
    if (n <= 7) return 3;   if (n <= 9) return 4;
    if (n <= 12) return 5;  if (n <= 15) return 6;
    if (n <= 17) return 7;  if (n <= 20) return 8;
    if (n <= 22) return 9;  if (n <= 25) return 10;
    if (n <= 27) return 11; if (n <= 30) return 12;
    
    long long b = 4LL * n - 1;
    long long det = b * b - 8LL * n * n;
    return std::ceil((b - std::sqrt(det)) / 4.0);
}

void solve_for_n(int n) {
    precompute_math_sums(n);
    int L = get_low_new(n);
    
    while (true) {
        std::array<int, 128> max_cap{};
        for (int j = 1; j < 2 * n; ++j) max_cap[j] = std::min(2 * L, 2 * n - j);

        SearchState root_state{};
        root_state.i = 2;
        root_state.cX = 1;
        root_state.cY = 0;
        root_state.fixed_math_sum = 1 * 1 - (4 * 1 - 1) * 1 + 2 * n * n + n;
        root_state.current_pair_sum = 0;
        root_state.X[0] = 1;

        int target_depth = std::min(24, 2 * n);
        std::vector<SearchState> prefixes = { root_state };
        std::atomic<bool> global_found{false};
        std::optional<SearchState> best_state;

        for (int step = 2; step <= target_depth; ++step) {
            std::vector<SearchState> next_q;
            next_q.reserve(prefixes.size() * 2);
            for (const auto& s : prefixes) {
                if (s.cX < n && s.can_place_X(L)) {
                    SearchState nx = s; nx.apply_X(n);
                    if (!nx.is_pruned(n, L, max_cap)) {
                        if (nx.i > 2 * n) { global_found = true; best_state = nx; break; }
                        next_q.push_back(nx);
                    }
                }
                if (global_found) break;
                if (s.cY < n && s.can_place_Y(L)) {
                    SearchState ny = s; ny.apply_Y();
                    if (!ny.is_pruned(n, L, max_cap)) {
                        if (ny.i > 2 * n) { global_found = true; best_state = ny; break; }
                        next_q.push_back(ny);
                    }
                }
                if (global_found) break;
            }
            if (global_found || prefixes.size() > 1000000) break;
            prefixes = std::move(next_q);
        }

        std::mutex mtx;
        if (!global_found.load(std::memory_order_relaxed)) {
            std::for_each(std::execution::par_unseq, prefixes.begin(), prefixes.end(), 
                [&](SearchState& initial_state) {
                    if (global_found.load(std::memory_order_relaxed)) return;

                    auto local_dfs = [&](this auto& self, SearchState& s) -> void {
                        if (global_found.load(std::memory_order_relaxed)) return;
                        
                        if (s.i > 2 * n) {
                            bool expected = false;
                            if (global_found.compare_exchange_strong(expected, true, std::memory_order_relaxed)) {
                                std::lock_guard lock(mtx);
                                best_state = s;
                            }
                            return;
                        }

                        if (s.cX < n && s.can_place_X(L)) {
                            int old_cps = s.current_pair_sum;
                            s.apply_X(n);
                            if (!s.is_pruned(n, L, max_cap)) self(s);
                            s.revert_X(n, old_cps);
                        }
                        if (s.cY < n && s.can_place_Y(L)) {
                            int old_cps = s.current_pair_sum;
                            s.apply_Y();
                            if (!s.is_pruned(n, L, max_cap)) self(s);
                            s.revert_Y(old_cps);
                        }
                    };

                    local_dfs(initial_state);
                });
        }

        if (best_state.has_value()) {
            auto best = best_state.value();
            std::cout << "      Limit: " << L << "\n";
            std::cout << "      X:[";
            for(int j = 0; j < n; ++j) std::cout << (int)best.X[j] << (j == n - 1 ? "" : ", ");
            std::cout << "]\n      Y:[";
            for(int j = 0; j < n; ++j) std::cout << (int)best.Y[j] << (j == n - 1 ? "" : ", ");
            std::cout << "]\n";
            break;
        }
        L++;
    }
}

int main() {
    std::cout << "  n | Min Max Difference Count | Compute Time\n";
    std::cout << "--------------------------------------------------\n";
    
    for (int i = 29; i <= 50; ++i) {
        auto start = std::chrono::high_resolution_clock::now();
        
        std::cout << std::setw(3) << i << " |\n";
        solve_for_n(i);
        
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> diff = end - start;
        std::cout << "      Time: " << std::fixed << std::setprecision(5) << diff.count() << "s\n";
        std::cout << "--------------------------------------------------\n";
    }
    return 0;
}