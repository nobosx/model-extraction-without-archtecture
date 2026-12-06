"""
Serial benchmark runner comparing linear width search (SEARCH_MODE=linear)
against accelerated width search (SEARCH_MODE=accel) on a patched workspace.

Suites:
  table1  21_30-20-15-10-10 (Sign & Signature) and 2_40-50-60-10 (Signature)
  deeper  203_30-20-16-12-10-10 (Sign & Signature) and 404_34-26-20-15-10-8-10 (Sign & Signature)
  mnist   3_784-64-64-10 (Sign & Signature)
  all     All three suites above

Usage:
    python extensions/accelerated-width-search/run_search_benchmark.py \
        --repo-dir ../work-search --suite table1 --modes linear accel
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

SUITES = {
    "table1": [
        {
            "id": "21_30-20-15-10-10_sign",
            "route": "sign",
            "script": "end_to_end_unknown_arch.py",
            "flavor": "e2e",
            "sizes": "30-20-15-10-10",
            "model_seed": 21,
            "attack_seed": 5,
            "extra_env": {},
        },
        {
            "id": "21_30-20-15-10-10_sig",
            "route": "sig",
            "script": "full_end_to_end_unknown_arch.py",
            "flavor": "fe2e",
            "sizes": "30-20-15-10-10",
            "model_seed": 21,
            "attack_seed": 0,
            "extra_env": {},
        },
        {
            "id": "2_40-50-60-10_sig",
            "route": "sig",
            "script": "full_end_to_end_unknown_arch.py",
            "flavor": "fe2e",
            "sizes": "40-50-60-10",
            "model_seed": 2,
            "attack_seed": 1,
            "extra_env": {},
        },
    ],
    "deeper": [
        {
            "id": "203_30-20-16-12-10-10_sign",
            "route": "sign",
            "script": "end_to_end_unknown_arch.py",
            "flavor": "e2e",
            "sizes": "30-20-16-12-10-10",
            "model_seed": 203,
            "attack_seed": 0,
            "extra_env": {"PARAM_SEARCH_AT_LOCATION": "1"},
        },
        {
            "id": "203_30-20-16-12-10-10_sig",
            "route": "sig",
            "script": "full_end_to_end_unknown_arch.py",
            "flavor": "fe2e",
            "sizes": "30-20-16-12-10-10",
            "model_seed": 203,
            "attack_seed": 0,
            "extra_env": {"PARAM_SEARCH_AT_LOCATION": "1"},
        },
        {
            "id": "404_34-26-20-15-10-8-10_sign",
            "route": "sign",
            "script": "end_to_end_unknown_arch.py",
            "flavor": "e2e",
            "sizes": "34-26-20-15-10-8-10",
            "model_seed": 404,
            "attack_seed": 0,
            "extra_env": {"PARAM_SEARCH_AT_LOCATION": "1"},
        },
        {
            "id": "404_34-26-20-15-10-8-10_sig",
            "route": "sig",
            "script": "full_end_to_end_unknown_arch.py",
            "flavor": "fe2e",
            "sizes": "34-26-20-15-10-8-10",
            "model_seed": 404,
            "attack_seed": 0,
            "extra_env": {"PARAM_SEARCH_AT_LOCATION": "1"},
        },
    ],
    "mnist": [
        {
            "id": "3_784-64-64-10_sign",
            "route": "sign",
            "script": "end_to_end_unknown_arch.py",
            "flavor": "e2e",
            "sizes": "784-64-64-10",
            "model_seed": 3,
            "attack_seed": 1,
            "extra_env": {},
        },
        {
            "id": "3_784-64-64-10_sig",
            "route": "sig",
            "script": "full_end_to_end_unknown_arch.py",
            "flavor": "fe2e",
            "sizes": "784-64-64-10",
            "model_seed": 3,
            "attack_seed": 0,
            "extra_env": {},
        },
    ],
}


def parse_attack_log(text):
    out = {
        "recovered_sizes": None,
        "total_time_stats": None,
        "total_queries": None,
        "search_stats": [],
        "layer_stats": [],
    }
    m = re.search(r"Done\. recovered_sizes = (\[[^\]]+\])", text)
    if m:
        out["recovered_sizes"] = json.loads(m.group(1))
    m = re.search(r"\[STATS\] total_time=([0-9.]+)s total_queries=(\d+)", text)
    if m:
        out["total_time_stats"] = float(m.group(1))
        out["total_queries"] = int(m.group(2))
    for line in text.splitlines():
        if line.startswith("[SEARCH-STATS]"):
            out["search_stats"].append(line.strip())
        elif line.startswith("[STATS] layer "):
            out["layer_stats"].append(line.strip())
    return out


def run_svd_check(repo_dir, sizes, model_seed, flavor, mode):
    real_pkl = os.path.join(repo_dir, "models", f"{model_seed}_{sizes}.pkl")
    rec_pkl = os.path.join(
        repo_dir,
        "models",
        "recovered_models",
        f"{model_seed}_{sizes}-{flavor}-{mode}.pkl",
    )
    if not os.path.exists(rec_pkl):
        return {"ok": False, "error": f"missing {rec_pkl}"}

    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false",
        }
    )
    p = subprocess.run(
        [sys.executable, "check_solution_svd.py", real_pkl, rec_pkl],
        cwd=repo_dir,
        env=env,
        capture_output=True,
        text=True,
    )
    txt = p.stdout + "\n" + p.stderr
    res = {"ok": p.returncode == 0, "raw_tail": "\n".join(txt.splitlines()[-25:])}
    bits_lines = [
        ln.strip()
        for ln in txt.splitlines()
        if any(k in ln.lower() for k in ["svd", "bound", "param", "weight", "random", "max", "bits", "2**"])
    ]
    res["summary_lines"] = bits_lines[-15:]
    return res


def run_one(repo_dir, log_dir, spec, mode, workers):
    model_pkl = os.path.join(repo_dir, "models", f"{spec['model_seed']}_{spec['sizes']}.pkl")
    if not os.path.isfile(model_pkl):
        raise FileNotFoundError(
            f"Victim model not found: {model_pkl}. "
            "For deeper models, run extensions/deeper-networks/generate_deep_victims.py first."
        )

    arch_dir = os.path.join(repo_dir, "arch-recovery")
    env = os.environ.copy()
    env.update(
        {
            "SEARCH_MODE": mode,
            "OUTPUT_FLAVOR_SUFFIX": f"-{mode}",
            "FE2E_POOL_WORKERS": str(workers),
            "E2E_POOL_WORKERS": str(workers),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false",
            "PYTHONUNBUFFERED": "1",
        }
    )
    env.update(spec["extra_env"])

    cmd = [
        sys.executable,
        spec["script"],
        spec["sizes"],
        str(spec["model_seed"]),
        "--seed",
        str(spec["attack_seed"]),
    ]
    log_path = os.path.join(log_dir, f"{spec['id']}_{mode}.log")
    print(f"\n>>> START {spec['id']} [{mode}] cmd={' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    with open(log_path, "w") as lf:
        p = subprocess.run(cmd, cwd=arch_dir, env=env, stdout=lf, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - t0
    txt = open(log_path, "r").read()
    parsed = parse_attack_log(txt)

    rec = {
        "id": spec["id"],
        "route": spec["route"],
        "sizes": spec["sizes"],
        "model_seed": spec["model_seed"],
        "attack_seed": spec["attack_seed"],
        "mode": mode,
        "returncode": p.returncode,
        "wall_sec": round(wall, 2),
        "parsed": parsed,
    }
    if p.returncode == 0:
        rec["svd"] = run_svd_check(repo_dir, spec["sizes"], spec["model_seed"], spec["flavor"], mode)
    else:
        rec["error_tail"] = "\n".join(txt.splitlines()[-25:])

    q = parsed["total_queries"]
    st = parsed["total_time_stats"]
    n_g = []
    for ln in parsed["search_stats"]:
        mm = re.search(r"n_guesses=(\d+)", ln)
        if mm:
            n_g.append(int(mm.group(1)))
    print(
        f"<<< END   {spec['id']} [{mode}] rc={p.returncode} wall={wall:.1f}s "
        f"stats_t={st} queries={q} guesses_per_layer={n_g} sum_guesses={sum(n_g)} "
        f"sizes={parsed['recovered_sizes']}",
        flush=True,
    )
    if p.returncode == 0 and "svd" in rec:
        for ln in rec["svd"].get("summary_lines", [])[-6:]:
            print(f"    [SVD] {ln}", flush=True)
    elif p.returncode != 0:
        print(f"    [ERR] {rec.get('error_tail', '')[-400:]}", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser(description="Serial linear vs. accel width-search benchmark runner.")
    ap.add_argument("--repo-dir", required=True, help="Path to a workspace patched with apply_search_patch.py.")
    ap.add_argument("--suite", choices=["table1", "deeper", "mnist", "all"], default="table1")
    ap.add_argument("--modes", nargs="+", choices=["linear", "accel"], default=["linear", "accel"])
    ap.add_argument("--workers", type=int, default=10, help="Pool worker count (default: 10).")
    ap.add_argument("--out-dir", default=None, help="Directory for logs and JSON summary (default: <repo-dir>/tmp/search_bench).")
    args = ap.parse_args()

    repo_dir = os.path.abspath(args.repo_dir)
    if not os.path.isdir(os.path.join(repo_dir, "arch-recovery", "src")):
        raise FileNotFoundError(f"Expected arch-recovery/src inside --repo-dir: {repo_dir}")

    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(repo_dir, "tmp", "search_bench")
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    if args.suite == "all":
        specs = SUITES["table1"] + SUITES["deeper"] + SUITES["mnist"]
    else:
        specs = SUITES[args.suite]

    out_json = os.path.join(out_dir, f"results_{args.suite}.json")
    results = []
    for spec in specs:
        for mode in args.modes:
            rec = run_one(repo_dir, log_dir, spec, mode, args.workers)
            results.append(rec)
            with open(out_json, "w") as f:
                json.dump(results, f, indent=2)

    print(f"\n=== SUITE {args.suite} COMPLETE ({len(results)} runs) -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
