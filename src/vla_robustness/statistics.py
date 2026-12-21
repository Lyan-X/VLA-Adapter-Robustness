"""Paired outcome statistics for the frozen evaluation protocol."""
import ast
import collections
import math
import numpy as np

SEED = 20261217
REPLICATES = 10000
IDENTITY = ("split", "benchmark", "episode_id", "task_id", "initial_state_id",
            "initial_state_hash", "category", "variant", "pair_seed", "environment_seed",
            "bddl_sha256", "state_file_sha256", "protocol_sha256")
HOLM_FAMILY = ("s1_8k_C1_minus_C0", "s1_selected_C1_minus_C0", "s1_10k_C1_minus_G",
               "s1_10k_G_minus_C2", "s1_10k_C1_minus_C2")


def wilson(k, n):
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("Invalid binomial count")
    z = 1.959963984540054
    p, den = k / n, 1 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [max(0., center-half), min(1., center+half)]


def exact_mcnemar(a, b):
    if min(a, b) < 0:
        raise ValueError("Negative discordant count")
    n = a + b
    return min(1., 2*sum(math.comb(n, i) for i in range(min(a, b)+1))/(2**n)) if n else 1.


def grouped(rows):
    groups = collections.defaultdict(dict)
    for r in rows:
        if r["success"] not in ("True", "False"):
            raise ValueError("Invalid success")
        key = (r["seed_label"], r["branch"], int(r["step"]), r["split"])
        if r["pair_key"] in groups[key]:
            raise ValueError("Duplicate pair key in " + str(key))
        groups[key][r["pair_key"]] = r
    return groups


def bootstrap(d, task):
    d, task = np.asarray(d, dtype=int), np.asarray(task, dtype=int)
    if not len(d) or np.any((task < 0) | (task > 9)):
        raise ValueError("Expected nonempty outcomes and task IDs 0 through 9")
    values = np.arange(int(d.min()), int(d.max())+1)
    counts = np.array([(d == v).sum() for v in values])
    draws = np.random.default_rng(SEED).multinomial(len(d), counts/len(d), size=REPLICATES)
    episode = 100 * (draws @ values) / len(d)
    totals = np.array([d[task == t].sum() for t in range(10)])
    sizes = np.array([(task == t).sum() for t in range(10)])
    indices = np.random.default_rng(SEED).integers(0, 10, size=(REPLICATES, 10))
    den = sizes[indices].sum(1)
    cluster = 100*totals[indices].sum(1)[den > 0]/den[den > 0]
    keep = len(d)-sizes > 0
    loo = 100*(totals.sum()-totals)[keep]/(len(d)-sizes)[keep]
    return dict(delta_pp=float(100*d.mean()),
                macro_delta_pp=float(100*np.mean(totals[sizes > 0]/sizes[sizes > 0])),
                episode_ci_pp=np.quantile(episode, [.025, .975]).tolist(),
                task_cluster_ci_pp=np.quantile(cluster, [.025, .975]).tolist(),
                task_cluster_lower95_pp=float(np.quantile(cluster, .05)),
                observed_tasks=int((sizes > 0).sum()),
                leave_one_task_out_range_pp=[float(loo.min()), float(loo.max())] if len(loo) else [])


def comparison(groups, spec):
    label, split = spec["label"], spec["split"]
    if label.startswith("s1_four_way_"):
        keys = [("s1", b, s, split) for b, s in
                (("C1", 10000), ("C0", 10000), ("C1", 8000), ("C0", 8000))]
    else:
        keys = [(*ast.literal_eval(spec[k]), split) for k in ("first", "second")]
    tables = [groups.get(k, {}) for k in keys]
    ids = sorted(set.intersection(*(set(t) for t in tables)))
    union = set.union(*(set(t) for t in tables))
    result = dict(label=label, split=split, n=len(ids), status="COMPLETE" if ids else "N/A",
                  first_missing=len(union-set(tables[0])), second_missing=len(union-set(tables[1])))
    if not ids:
        return result
    for key in ids:
        identity = tuple(tables[0][key][c] for c in IDENTITY)
        if any(tuple(t[key][c] for c in IDENTITY) != identity for t in tables[1:]):
            raise ValueError("Pair identity mismatch: " + key)
    ys = [np.array([t[k]["success"] == "True" for k in ids], dtype=int) for t in tables]
    tasks = np.array([int(tables[0][k]["task_id"]) for k in ids])
    if len(ys) == 2:
        x, y = ys
        a, b = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
        result.update(both_success=int(((x == 1) & (y == 1)).sum()), first_only=a,
                      second_only=b, both_failure=int(((x == 0) & (y == 0)).sum()),
                      exact_p=exact_mcnemar(a, b))
        d = x-y
    else:
        d = ys[0]-ys[1]-ys[2]+ys[3]
    result.update(bootstrap(d, tasks))
    return result


def holm(results):
    lookup = {r["label"]: r for r in results}
    order = sorted(HOLM_FAMILY, key=lambda k: lookup[k]["exact_p"])
    last = 0.
    for i, key in enumerate(order):
        last = min(1., max(last, (len(order)-i)*lookup[key]["exact_p"]))
        lookup[key]["holm_p"] = last


def rates(groups):
    result = []
    indices = np.random.default_rng(SEED).integers(0, 10, size=(REPLICATES, 10))
    for (seed, branch, step, split), table in sorted(groups.items()):
        rows = list(table.values())
        n, wins = len(rows), sum(r["success"] == "True" for r in rows)
        sizes = np.array([sum(int(r["task_id"]) == t for r in rows) for t in range(10)])
        totals = np.array([sum(int(r["task_id"]) == t and r["success"] == "True" for r in rows)
                           for t in range(10)])
        den = sizes[indices].sum(1)
        cluster = totals[indices].sum(1)[den > 0]/den[den > 0]
        lo, hi = wilson(wins, n)
        cl, ch = np.quantile(cluster, [.025, .975])
        result.append(dict(seed=seed, branch=branch, step=step, split=split, n=n,
                           successes=wins, rate=wins/n, episode_wilson_low=lo,
                           episode_wilson_high=hi, task_cluster_low=float(cl), task_cluster_high=float(ch)))
    return result


def recompute(rows, specs):
    groups = grouped(rows)
    effects = [comparison(groups, spec) for spec in specs]
    holm(effects)
    return rates(groups), effects
