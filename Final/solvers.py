import time
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, milp, LinearConstraint, Bounds


def build_problem_structures(papers, reviewers, valid_pairs):
    """Build index mappings, similarity matrix, and valid reviewer lists per paper."""
    n = len(papers)
    m = len(reviewers)

    paper_id_to_idx = {row[0]: idx for idx, row in enumerate(papers)}
    reviewer_id_to_idx = {row[0]: idx for idx, row in enumerate(reviewers)}

    sim_matrix = np.zeros((n, m), dtype=np.float64)
    valid_reviewers = [[] for _ in range(n)]
    valid_probs = [[] for _ in range(n)]

    pair_p_idx = []
    pair_r_idx = []
    pair_sim = []

    for p_id, r_id, sim in valid_pairs:
        i = paper_id_to_idx[p_id]
        j = reviewer_id_to_idx[r_id]
        sim_matrix[i, j] = sim
        valid_reviewers[i].append(j)
        pair_p_idx.append(i)
        pair_r_idx.append(j)
        pair_sim.append(sim)

    for i in range(n):
        valid_reviewers[i] = np.array(valid_reviewers[i], dtype=np.int32)
        sims = sim_matrix[i, valid_reviewers[i]]
        total = np.sum(sims)
        if total > 0:
            valid_probs[i] = sims / total
        else:
            valid_probs[i] = np.ones(len(sims)) / max(1, len(sims))

    return {
        "n": n,
        "m": m,
        "sim_matrix": sim_matrix,
        "valid_reviewers": valid_reviewers,
        "valid_probs": valid_probs,
        "pair_p_idx": np.array(pair_p_idx, dtype=np.int32),
        "pair_r_idx": np.array(pair_r_idx, dtype=np.int32),
        "pair_sim": np.array(pair_sim, dtype=np.float64),
    }


def check_feasibility(n: int, m: int, k1: int, k2: int, capacities: np.ndarray, valid_reviewers: list) -> tuple[bool, str]:
    """Check necessary feasibility conditions before running solvers."""
    if n == 0 or m == 0:
        return False, "Không có dữ liệu bài báo hoặc chuyên gia."
    if k1 < 1 or k2 < k1:
        return False, f"Định mức không hợp lệ: K1={k1}, K2={k2} (yêu cầu 1 <= K1 <= K2)."
    if np.any(capacities < 0):
        return False, "Năng lực chuyên gia C_j không được âm."
    total_cap = int(np.sum(capacities))
    if n * k1 > total_cap:
        return (
            False,
            f"Không đủ tổng năng lực phản biện: cần tối thiểu n*K1 = {n * k1} lượt, "
            f"nhưng tổng C_j = {total_cap}.",
        )
    for i, vr in enumerate(valid_reviewers):
        if len(vr) < k1:
            return (
                False,
                f"Bài báo thứ {i + 1} chỉ có {len(vr)} chuyên gia không xung đột (< K1={k1}).",
            )
    return True, "OK"


def solve_ilp_lp(
    papers: list,
    reviewers: list,
    valid_pairs: list,
    k1: int,
    k2: int,
    capacities: list[int],
) -> dict:
    """
    Solve the paper-reviewer assignment problem via LP relaxation (HiGHS)
    and fall back to MILP if any variable is fractional.
    """
    t0 = time.perf_counter()
    data = build_problem_structures(papers, reviewers, valid_pairs)
    n, m = data["n"], data["m"]
    cap_arr = np.array(capacities, dtype=np.float64)

    ok, msg = check_feasibility(n, m, k1, k2, cap_arr, data["valid_reviewers"])
    if not ok:
        return {"feasible": False, "message": msg, "runtime_sec": time.perf_counter() - t0}

    p_idx = data["pair_p_idx"]
    r_idx = data["pair_r_idx"]
    sims = data["pair_sim"]
    num_vars = len(sims)
    var_ids = np.arange(num_vars, dtype=np.int32)

    c = -sims

    rows = np.concatenate([p_idx, n + r_idx])
    cols = np.concatenate([var_ids, var_ids])
    vals = np.ones(2 * num_vars, dtype=np.float64)
    A = sparse.csc_matrix((vals, (rows, cols)), shape=(n + m, num_vars))

    lb = np.concatenate([np.full(n, k1, dtype=np.float64), np.zeros(m, dtype=np.float64)])
    ub = np.concatenate([np.full(n, k2, dtype=np.float64), cap_arr])

    A_ub = sparse.vstack([A, -A], format="csc")
    b_ub = np.concatenate([ub, -lb])

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0.0, 1.0), method="highs")
    solver_note = "LP nới lỏng (nghiệm tự nhiên nguyên do tính TU)"

    if not res.success:
        return {
            "feasible": False,
            "message": f"Bài toán vô nghiệm ({res.message}).",
            "runtime_sec": time.perf_counter() - t0,
        }

    x = res.x
    if np.max(np.abs(x - np.round(x))) > 1e-5:
        constraints = LinearConstraint(A, lb, ub)
        integrality = np.ones(num_vars, dtype=np.int32)
        bounds = Bounds(np.zeros(num_vars), np.ones(num_vars))
        milp_res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)
        if not milp_res.success:
            return {
                "feasible": False,
                "message": f"MILP không tìm được nghiệm ({milp_res.message}).",
                "runtime_sec": time.perf_counter() - t0,
            }
        x = milp_res.x
        solver_note = "MILP (Nhánh cắt HiGHS)"

    chosen = np.where(x > 0.5)[0]
    assignments = []
    loads = np.zeros(m, dtype=np.int32)
    total_score = 0.0

    for idx in chosen:
        i = int(p_idx[idx])
        j = int(r_idx[idx])
        s = float(sims[idx])
        assignments.append((papers[i][0], reviewers[j][0], s))
        loads[j] += 1
        total_score += s

    runtime = time.perf_counter() - t0
    return {
        "feasible": True,
        "method": f"ILP/LP ({solver_note})",
        "assignments": assignments,
        "loads": loads,
        "total_score": round(total_score, 4),
        "load_std": round(float(np.std(loads)), 4),
        "runtime_sec": round(runtime, 4),
        "message": "Tìm thấy nghiệm tối ưu toàn cục.",
    }


def solve_ga_local_search(
    papers: list,
    reviewers: list,
    valid_pairs: list,
    k1: int,
    k2: int,
    capacities: list[int],
    pop_size: int = 25,
    generations: int = 40,
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.15,
    load_balance_weight: float = 0.05,
    seed: int = 42,
) -> dict:
    """
    Solve the paper-reviewer assignment problem using Genetic Algorithm + Local Search
    (Memetic Algorithm) with load balancing and capacity repair.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    data = build_problem_structures(papers, reviewers, valid_pairs)
    n, m = data["n"], data["m"]
    sim_matrix = data["sim_matrix"]
    valid_reviewers = data["valid_reviewers"]
    valid_probs = data["valid_probs"]
    cap_arr = np.array(capacities, dtype=np.int32)

    ok, msg = check_feasibility(n, m, k1, k2, cap_arr, valid_reviewers)
    if not ok:
        return {"feasible": False, "message": msg, "runtime_sec": time.perf_counter() - t0}

    penalty_weight = 10.0

    def compute_loads_and_score(chrom):
        loads = np.zeros(m, dtype=np.int32)
        total_sim = 0.0
        for i in range(n):
            rev_list = chrom[i]
            loads[rev_list] += 1
            total_sim += float(np.sum(sim_matrix[i, rev_list]))
        return loads, total_sim

    def evaluate(chrom):
        loads, total_sim = compute_loads_and_score(chrom)
        mean_l = np.mean(loads)
        balance_pen = load_balance_weight * float(np.sum((loads - mean_l) ** 2))
        overload = int(np.sum(np.maximum(0, loads - cap_arr)))
        fitness = total_sim - balance_pen - penalty_weight * overload
        return fitness, total_sim, loads, overload

    def repair_overload(chrom, loads):
        overloaded = np.where(loads > cap_arr)[0]
        if len(overloaded) == 0:
            return
        paper_sets = [set(g) for g in chrom]
        for r_over in overloaded:
            candidate_papers = [i for i in range(n) if r_over in paper_sets[i]]
            rng.shuffle(candidate_papers)
            for i in candidate_papers:
                if loads[r_over] <= cap_arr[r_over]:
                    break
                vr = valid_reviewers[i]
                avail = [int(r) for r in vr if loads[r] < cap_arr[r] and r not in paper_sets[i]]
                if not avail:
                    continue
                best_r = max(avail, key=lambda r: sim_matrix[i, r])
                paper_sets[i].remove(r_over)
                paper_sets[i].add(best_r)
                loads[r_over] -= 1
                loads[best_r] += 1
        for i in range(n):
            chrom[i] = list(paper_sets[i])

    def local_search(chrom, max_steps=120):
        loads, _ = compute_loads_and_score(chrom)
        repair_overload(chrom, loads)
        paper_sets = [set(g) for g in chrom]
        mean_l = float(np.mean(loads))

        sample_papers = rng.integers(0, n, size=min(max_steps, n))
        for i in sample_papers:
            vr = valid_reviewers[i]
            avail = [int(r) for r in vr if loads[r] < cap_arr[r] and r not in paper_sets[i]]
            if not avail:
                continue
            cur_list = list(paper_sets[i])
            r_old = min(cur_list, key=lambda r: sim_matrix[i, r])
            best_r = max(
                avail,
                key=lambda r: sim_matrix[i, r] - load_balance_weight * (2 * (loads[r] - mean_l) + 1),
            )
            delta_sim = sim_matrix[i, best_r] - sim_matrix[i, r_old]
            delta_bal = load_balance_weight * (
                ((loads[r_old] - mean_l) ** 2 + (loads[best_r] - mean_l) ** 2)
                - ((loads[r_old] - 1 - mean_l) ** 2 + (loads[best_r] + 1 - mean_l) ** 2)
            )
            if delta_sim + delta_bal > 1e-6:
                paper_sets[i].remove(r_old)
                paper_sets[i].add(best_r)
                loads[r_old] -= 1
                loads[best_r] += 1

        for i in range(n):
            chrom[i] = list(paper_sets[i])
        return chrom

    def create_individual():
        chrom = []
        loads = np.zeros(m, dtype=np.int32)
        for i in range(n):
            k_i = k1 if k1 == k2 else int(rng.integers(k1, k2 + 1))
            vr = valid_reviewers[i]
            probs = valid_probs[i].copy()
            under_cap = (loads[vr] < cap_arr[vr]).astype(np.float64)
            weights = probs * (0.1 + 10.0 * under_cap)
            w_sum = np.sum(weights)
            if w_sum > 0:
                weights /= w_sum
            else:
                weights = None
            chosen = rng.choice(vr, size=k_i, replace=False, p=weights)
            chrom.append([int(x) for x in chosen])
            loads[chosen] += 1
        repair_overload(chrom, loads)
        return chrom

    population = [create_individual() for _ in range(pop_size)]
    evals = [evaluate(ind) for ind in population]

    best_idx = int(np.argmax([e[0] for e in evals]))
    best_chrom = [g[:] for g in population[best_idx]]
    best_eval = evals[best_idx]

    elite_count = max(2, pop_size // 10)
    no_improve = 0

    for _gen in range(generations):
        order = np.argsort([e[0] for e in evals])[::-1]
        new_pop = [[g[:] for g in population[idx]] for idx in order[:elite_count]]

        while len(new_pop) < pop_size:
            t1 = rng.choice(pop_size, size=min(3, pop_size), replace=False)
            p1 = population[int(t1[int(np.argmax([evals[idx][0] for idx in t1]))])]
            t2 = rng.choice(pop_size, size=min(3, pop_size), replace=False)
            p2 = population[int(t2[int(np.argmax([evals[idx][0] for idx in t2]))])]

            if rng.random() < crossover_rate:
                mask = rng.random(n) < 0.5
                child = [p1[i][:] if mask[i] else p2[i][:] for i in range(n)]
            else:
                child = [g[:] for g in p1]

            if rng.random() < mutation_rate:
                num_mut = max(1, n // 50)
                mut_papers = rng.integers(0, n, size=num_mut)
                for i in mut_papers:
                    cur_set = set(child[i])
                    if k1 < k2 and rng.random() < 0.3:
                        if len(cur_set) < k2:
                            cand = [int(r) for r in valid_reviewers[i] if r not in cur_set]
                            if cand:
                                child[i].append(int(rng.choice(cand)))
                        elif len(cur_set) > k1:
                            child[i].pop(int(rng.integers(0, len(child[i]))))
                    else:
                        cand = [int(r) for r in valid_reviewers[i] if r not in cur_set]
                        if cand and child[i]:
                            pos = int(rng.integers(0, len(child[i])))
                            child[i][pos] = int(rng.choice(cand))

            new_pop.append(child)

        for idx in range(min(3, len(new_pop))):
            new_pop[idx] = local_search(new_pop[idx], max_steps=150)

        population = new_pop
        evals = [evaluate(ind) for ind in population]

        cur_best_idx = int(np.argmax([e[0] for e in evals]))
        if evals[cur_best_idx][0] > best_eval[0] + 1e-6:
            best_chrom = [g[:] for g in population[cur_best_idx]]
            best_eval = evals[cur_best_idx]
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 25:
                break

    best_chrom = local_search(best_chrom, max_steps=n)
    _best_fitness, best_sim, best_loads, best_overload = evaluate(best_chrom)

    assignments = []
    for i in range(n):
        p_id = papers[i][0]
        for j in best_chrom[i]:
            r_id = reviewers[j][0]
            assignments.append((p_id, r_id, float(sim_matrix[i, j])))

    runtime = time.perf_counter() - t0
    status_msg = (
        "Hoàn tất tối ưu GA + Local Search."
        if best_overload == 0
        else f"Hoàn tất (còn {best_overload} lượt vượt năng lực C_j do ràng buộc quá chặt)."
    )
    return {
        "feasible": best_overload == 0,
        "method": "GA + Tối ưu cục bộ",
        "assignments": assignments,
        "loads": best_loads,
        "total_score": round(best_sim, 4),
        "load_std": round(float(np.std(best_loads)), 4),
        "runtime_sec": round(runtime, 4),
        "message": status_msg,
    }


def compare_with_actual(
    papers: list,
    reviewers: list,
    assignments: list,
    actual_by_paper: dict,
) -> dict:
    """
    Compare solver assignments against actual reviewer assignments from Hugging Face.
    """
    rev_info = {r[0]: (r[1], r[2]) for r in reviewers}  # reviewer_id -> (code, name)

    algo_by_paper: dict[int, set[int]] = {}
    for p_id, r_id, _sim in assignments:
        algo_by_paper.setdefault(p_id, set()).add(r_id)

    total_papers_with_actual = 0
    hit_papers = 0
    total_actual_pairs = 0
    matched_pairs = 0
    rows = []

    for p in papers:
        p_id, p_code, p_title = p[0], p[1], p[2]
        algo_set = algo_by_paper.get(p_id, set())
        act_list = actual_by_paper.get(p_id, [])
        act_set = {rid for rid, _sug in act_list}

        if act_set:
            total_papers_with_actual += 1
            total_actual_pairs += len(act_set)

        overlap = algo_set & act_set
        if overlap:
            hit_papers += 1
            matched_pairs += len(overlap)

        algo_str = ", ".join(f"{rev_info[rid][0]} ({rev_info[rid][1]})" for rid in sorted(algo_set))
        act_str = ", ".join(f"{rev_info[rid][0]} ({rev_info[rid][1]})" for rid in sorted(act_set))
        match_str = ", ".join(f"{rev_info[rid][0]}" for rid in sorted(overlap)) if overlap else "-"
        status_str = f"Khớp {len(overlap)}/{len(act_set)}" if act_set else "Không có GT"

        rows.append((p_code, p_title, algo_str, act_str, match_str, status_str))

    total_algo_pairs = len(assignments)
    hit_rate = (hit_papers / total_papers_with_actual) if total_papers_with_actual else 0.0
    precision = (matched_pairs / total_algo_pairs) if total_algo_pairs else 0.0
    recall = (matched_pairs / total_actual_pairs) if total_actual_pairs else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "total_papers_with_actual": total_papers_with_actual,
        "hit_papers": hit_papers,
        "hit_rate": hit_rate,
        "total_algo_pairs": total_algo_pairs,
        "total_actual_pairs": total_actual_pairs,
        "matched_pairs": matched_pairs,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "rows": rows,
    }
