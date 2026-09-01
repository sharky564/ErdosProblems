"""
CP-SAT tools for B(a,b,c), with cuts auto-generated from a
table of PROVEN values. Successor to v2 (which hardcoded the (4,4)-cross-section
cuts); this version works for any box, so it drives the s=5 campaign.

B(a,b,c) = max size of a bad-triple-free subset of [0,a]x[0,b]x[0,c].

USAGE
  python erdos_problem_536.py value a b c [--known x,y,z=V ...]
  python erdos_problem_536.py refute a b c V [--known x,y,z=V ...]

All seventeen proven 3D values are already embedded (see KNOWN below). Any value
YOU prove (status OPTIMAL) can be fed back with --known to become cuts for the
next, larger box. NEVER pass an incumbent from a timed-out run: a lower bound is
not a valid upper-bound cut and could produce a false refutation.

CUTS (all provably valid):
  * m parallel slices along an axis induce exactly the problem of the box with
    that axis replaced by m-1 (order-isomorphism lemma: badness depends only on
    which points attain each coordinate maximum). So:
      - single slices (m=1) get the exact 2D Gamma-free bound (other dims sum)+1;
      - m >= 2 slices get the KNOWN value of the corresponding smaller box,
        whenever it is in the table.

SYMMETRY: coordinate permutations preserving the box shape are automorphisms
(reflections are NOT); lexicographic symmetry breaking over that group is added.

REFUTATION uses sum(x) == V+1 (valid by downward closure of feasible sets).

s=5 CAMPAIGN (balanced conjecture predicts B(5,5,5)=47):
  value 4 4 5              # balanced predicts 37; ALL cuts already in the table
  value 1 4 5              # thin conjecture predicts 19  (fast)
  value 1 5 5              # thin predicts 21             (fast)
  value 2 5 5 --known 1,5,5=<V>
  value 5 5 2 ...          # etc: climb, feeding each OPTIMAL value back in
  value 5 5 3 / 5 5 4 with accumulated --known flags
  refute 5 5 5 47 --known <everything you proved>

B(a, b, c) = (a + 1)(b + c - a/2) + 2
B(2, 2, 6) = (2 + 1)(2 + 6 - 2/2) + 2 = 3 x 7 + 2
"""
import argparse
import os
import sys
from itertools import combinations, permutations, product
from math import comb

try:
    from ortools.sat.python import cp_model
except ImportError:
    sys.exit("pip install ortools")

# All PROVEN exact 3D values (keys sorted ascending).
KNOWN = {
    # total = 3
    (1, 1, 1): 5,
    # total = 4
    (1, 1, 2): 7,
    # total = 5
    (1, 1, 3): 9, (1, 2, 2): 9,
    # total = 6
    (1, 1, 4): 11, (1, 2, 3): 11, (2, 2, 2): 11,
    # total = 7
    (1, 1, 5): 13, (1, 2, 4): 13, (1, 3, 3): 13, (2, 2, 3): 14,
    # total = 8
    (1, 1, 6): 15, (1, 2, 5): 15, (1, 3, 4): 15, (2, 2, 4): 17, (2, 3, 3): 17,
    # total = 9
    (1, 1, 7): 17, (1, 2, 6): 17, (1, 3, 5): 17, (1, 4, 4): 17, (2, 2, 5): 20,
    (2, 3, 4): 20, (3, 3, 3): 20,
    # total = 10
    (1, 1, 8): 19, (1, 2, 7): 19, (1, 3, 6): 19, (1, 4, 5): 19, (2, 2, 6): 23,
    (2, 3, 5): 23, (2, 4, 4): 23, (3, 3, 4): 24,
    # total = 11
    (1, 1, 9): 21, (1, 2, 8): 21, (1, 3, 7): 21, (1, 4, 6): 21, (1, 5, 5): 21,
    (2, 2, 7): 26, (2, 3, 6): 26, (2, 4, 5): 26, (3, 3, 5): 28, (3, 4, 4): 28,
    # total = 12
    (1, 1, 10): 23, (1, 2, 9): 23, (1, 3, 8): 23, (1, 4, 7): 23, (1, 5, 6): 23,
    (2, 2, 8): 29, (2, 3, 7): 29, (2, 4, 6): 29, (2, 5, 5): 29, (3, 3, 6): 32,
    (3, 4, 5): 32, (4, 4, 4): 32,
    # total = 13
    (1, 1, 11): 25, (1, 2, 10): 25, (1, 3, 9): 25, (1, 4, 8): 25, (1, 5, 7): 25,
    (1, 6, 6): 25, (2, 2, 9): 32, (2, 3, 8): 32, (2, 4, 7): 32, (2, 5, 6): 32,
    (3, 3, 7): 36, (3, 4, 6): 36, (3, 5, 5): 36, (4, 4, 5): 36,
    # total = 14
    (1, 1, 12): 27, (1, 2, 11): 27, (1, 3, 10): 27, (1, 4, 9): 27, (1, 5, 8): 27,
    (1, 6, 7): 27, (2, 2, 10): 35, (2, 3, 9): 35, (2, 4, 8): 35, (2, 5, 7): 35,
    (2, 6, 6): 35, (3, 3, 8): 40, (3, 4, 7): 40, (3, 5, 6): 40, (4, 4, 6): 41,
    (4, 5, 5): 41,
    # total = 15
    (1, 1, 13): 29, (1, 2, 12): 29, (1, 3, 11): 29, (1, 4, 10): 29, (1, 5, 9): 29,
    (1, 6, 8): 28, (1, 7, 7): 29, (2, 2, 11): 38, (2, 3, 10): 38, (2, 4, 9): 38,
    (2, 5, 8): 38, (2, 6, 7): 38, (3, 3, 9): 44, (3, 4, 8): 44, (3, 5, 7): 44,
    (3, 6, 6): 44, (3, 5, 7): 44, (3, 6, 6): 44, (4, 4, 7): 46, (4, 5, 6): 46,
}

# B(1, b, c) = 2(b + c) - 1 + 2
# B(2, b, c) = 3(b + c) - 3 + 2
# B(3, b, c) = 4(b + c) - 6 + 2
# B(4, b, c) = 5(b + c) - 10 + 2
# B(a, b, c) = (a + 1)(b + c - a/2) + 2

_uid = [0]


def _bv(model, tag):
    _uid[0] += 1
    return model.NewBoolVar(f"{tag}{_uid[0]}")


def is_bad(p, q, r):
    for c in range(len(p)):
        v = sorted((p[c], q[c], r[c]))
        if v[2] != v[1]:
            return False
    return True


def add_lex_le(model, xs, ys):
    prev = None
    for i in range(len(xs)):
        if prev is None:
            model.Add(xs[i] <= ys[i])
        else:
            model.Add(xs[i] <= ys[i]).OnlyEnforceIf(prev)
        eq = _bv(model, "eq")
        model.Add(xs[i] == ys[i]).OnlyEnforceIf(eq)
        model.Add(xs[i] != ys[i]).OnlyEnforceIf(eq.Not())
        cur = _bv(model, "pf")
        if prev is None:
            model.AddImplication(cur, eq)
            model.AddImplication(eq, cur)
        else:
            model.AddBoolAnd([prev, eq]).OnlyEnforceIf(cur)
            model.AddBoolOr([prev.Not(), eq.Not()]).OnlyEnforceIf(cur.Not())
        prev = cur


def build(dims, known, card=None, maximize=False, symmetry=True,
          max_cuts_per_family=600):
    pts = list(product(*[range(d + 1) for d in dims]))
    n = len(pts)
    pidx = {p: i for i, p in enumerate(pts)}
    model = cp_model.CpModel()
    x = [model.NewBoolVar(f"x{i}") for i in range(n)]

    ntri = 0
    for a, b, c in combinations(range(n), 3):
        if is_bad(pts[a], pts[b], pts[c]):
            model.Add(x[a] + x[b] + x[c] <= 2)
            ntri += 1

    ncut = 0
    for d in range(3):
        others = sorted(dims[e] for e in range(3) if e != d)
        L = dims[d] + 1
        for m in range(1, L):          # m parallel slices ~ box with axis = m-1
            if m == 1:
                ub = others[0] + others[1] + 1   # exact Gamma-free bound
            else:
                ub = known.get(tuple(sorted(others + [m - 1])))
                if ub is None:
                    continue
            if comb(L, m) > max_cuts_per_family:
                continue
            for ks in combinations(range(L), m):
                model.Add(sum(x[i] for i, p in enumerate(pts)
                              if p[d] in ks) <= ub)
                ncut += 1

    nsym = 0
    if symmetry:
        for sigma in permutations(range(3)):
            if sigma == (0, 1, 2):
                continue
            if tuple(dims[s] for s in sigma) != tuple(dims):
                continue
            ys = [x[pidx[tuple(p[s] for s in sigma)]] for p in pts]
            add_lex_le(model, x, ys)
            nsym += 1

    if card is not None:
        model.Add(sum(x) == card)
    if maximize:
        model.Maximize(sum(x))
    return model, x, pts, ntri, ncut, nsym


def solve(model, workers, tl=None, log=False):
    s = cp_model.CpSolver()
    s.parameters.num_search_workers = workers
    if tl:
        s.parameters.max_time_in_seconds = float(tl)
    s.parameters.log_search_progress = log
    return s, s.Solve(model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["value", "refute"])
    ap.add_argument("a", type=int)
    ap.add_argument("b", type=int)
    ap.add_argument("c", type=int)
    ap.add_argument("V", type=int, nargs="?")
    ap.add_argument("--known", action="append", default=[],
                    help="extra PROVEN value, e.g. --known 1,5,5=21")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--time", type=float)
    ap.add_argument("--log", action="store_true")
    ap.add_argument("--nosym", action="store_true")
    args = ap.parse_args()
    dims = [args.a, args.b, args.c]

    known = dict(KNOWN)
    for spec in args.known:
        key, val = spec.split("=")
        known[tuple(sorted(int(t) for t in key.split(",")))] = int(val)

    if args.mode == "value":
        model, x, pts, ntri, ncut, nsym = build(
            dims, known, maximize=True, symmetry=not args.nosym)
        print(f"box {tuple(dims)}: {len(pts)} pts, {ntri} triples, "
              f"{ncut} cuts, {nsym} symmetry constraints")
        s, st = solve(model, args.workers, args.time, args.log)
        val = (int(s.ObjectiveValue())
               if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None)
        print(f"status={s.StatusName(st)}  value={val}")
        if st == cp_model.OPTIMAL:
            print(f"==> PROVEN: B{tuple(dims)} = {val}")
        elif val is not None:
            print(f"==> lower bound only: B{tuple(dims)} >= {val} "
                  f"(NOT a valid cut value)")
        return

    V = args.V
    if V is None:
        sys.exit("refute mode needs V, e.g.: refute 5 5 5 47")
    m1, *_ = build(dims, known, card=V, symmetry=not args.nosym)
    s1, st1 = solve(m1, args.workers, args.time, args.log)
    print(f"size == {V}:   {s1.StatusName(st1)}")
    m2, x2, pts, ntri, ncut, nsym = build(
        dims, known, card=V + 1, symmetry=not args.nosym)
    print(f"refuting {V + 1}: {len(pts)} pts, {ntri} triples, "
          f"{ncut} cuts, {nsym} symmetry constraints")
    s2, st2 = solve(m2, args.workers, args.time, args.log)
    print(f"size == {V + 1}: {s2.StatusName(st2)}")
    if st1 in (cp_model.OPTIMAL, cp_model.FEASIBLE) and st2 == cp_model.INFEASIBLE:
        print(f"\n==> PROVEN: B{tuple(dims)} = {V}")
    elif st2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print(f"\n==> a set of size {V + 1} EXISTS: B{tuple(dims)} > {V}")
    else:
        print("\n==> inconclusive (time limit); rerun with more time")


if __name__ == "__main__":
    # main()
    for total in range(13, 17):
        for num1 in range(1, total // 3 + 1):
            for num2 in range(num1, 2 * (total // 3) + 1):
                num3 = total - num1 - num2
                if num1 <= num2 <= num3:
                    dims = (num1, num2, num3)
                    if dims not in KNOWN:
                        model, x, pts, ntri, ncut, nsym = build(
                            dims, KNOWN, maximize=True)
                        print(f"box {tuple(dims)}: {len(pts)} pts, {ntri} triples, "
                            f"{ncut} cuts, {nsym} symmetry constraints")
                        s, st = solve(model, 8)
                        val = (int(s.ObjectiveValue())
                            if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None)
                        print(f"status={s.StatusName(st)}  value={val}")
                        if st == cp_model.OPTIMAL:
                            print(f"==> PROVEN: B{tuple(dims)} = {val}")
                        elif val is not None:
                            print(f"==> lower bound only: B{tuple(dims)} >= {val} "
                                f"(NOT a valid cut value)")
                        KNOWN[dims] = val
                    print(dims, KNOWN[dims])
    print(KNOWN)