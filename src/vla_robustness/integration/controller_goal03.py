"""Durable, budgeted scheduler for the preregistered Goal 03 stages."""
import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

os.environ["TZ"] = "Asia/Shanghai"
time.tzset()
CODE = Path(__file__).resolve().parent
E = CODE.parent
ROOT = E.parent
CFG = json.loads((CODE / "protocol_goal03.json").read_text(encoding="utf-8"))
EST = CFG["estimate_gpu_hours"]
CONTROL = E / "goal03_control_20261217_002"
CONTROL.mkdir(exist_ok=True)
LIMIT = CFG["budget_gpu_hours"] * 3600
RESERVE = CFG["reserve_fraction"]
ACTIVE = {}
JOBS = {}
RESUME = {}
GATES = []


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def state(status, **kw):
    obj = dict(status=status, timestamp=dt.datetime.now().astimezone().isoformat(), **kw)
    tmp = CONTROL / "state.json.new"
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, CONTROL / "state.json")


def log(message, **kw):
    obj = dict(time=dt.datetime.now().astimezone().isoformat(), message=message, **kw)
    with (CONTROL / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def live(pid, ticks):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[21] == str(ticks)
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return False


def proc_ticks(pid):
    return Path(f"/proc/{pid}/stat").read_text().split()[21]


def scan():
    for run in sorted(E.glob("goal03_*")):
        specfile = run / "job_spec.json"
        if not specfile.is_file():
            continue
        spec = read(specfile)
        ident = spec["id"]
        result = read(run / "job_result.json") if (run / "job_result.json").is_file() else None
        launch = read(run / "launch.json") if (run / "launch.json").is_file() else None
        record = dict(run=run, spec=spec, result=result, launch=launch)
        retired_path = CONTROL / "retired_attempts_v5.json"
        retired = read(retired_path) if retired_path.is_file() else {}
        if run.name in retired:
            assert result and result["status"] == "FAILED"
            assert sha(run / retired[run.name]["reason_file"]) == retired[run.name]["reason_sha256"]
            assert sha(run / "job_result.json") == retired[run.name]["result_sha256"]
            ident = ident + "__attempt__" + run.name
        elif (run / "storage_stop_reason.json").is_file():
            reason = read(run / "storage_stop_reason.json")
            assert result and result["status"] == "FAILED" and spec["kind"] == "train"
            assert reason["classification"] == "infrastructure_storage_exhaustion"
            ident = ident + "__attempt__" + run.name
        elif (run / "recovery_reason.json").is_file():
            reason = read(run / "recovery_reason.json")
            assert result and result["status"] == "FAILED"
            assert reason["classification"] in ("infrastructure_resource_contention", "infrastructure_implementation")
            assert sha(run / "job_result.json") == reason["failed_result_sha256"]
            ident = ident + "__attempt__" + run.name
        if ident in JOBS:
            raise RuntimeError(f"Duplicate job ID {ident}; inspect retry chain")
        JOBS[ident] = record
        if (run / "recovery_reason.json").is_file():
            reason = read(run / "recovery_reason.json")
            if reason.get("resume_episodes"):
                old = RESUME.get(spec["id"])
                if old is None or launch["started_unix"] > old["launch"]["started_unix"]:
                    RESUME[spec["id"]] = record
        if result is None:
            if not launch or not live(launch["pid"], launch["process_start_ticks"]):
                raise RuntimeError(f"Job {ident} has no live process or terminal result: {run}")
            ACTIVE[ident] = record


def used():
    total = 0.0
    for record in JOBS.values():
        if record["result"]:
            total += record["result"]["gpu_wall_seconds"]
        elif record["launch"]:
            total += max(0, time.time() - record["launch"]["started_unix"])
    return total


def free_gpus():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True, timeout=15)
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                    "--format=csv,noheader,nounits"], text=True, timeout=15)
    busy = {r[0].strip() for r in csv.reader(apps.splitlines()) if r}
    reserved = {r["launch"]["gpu"] for r in ACTIVE.values()}
    out_ids = []
    for row in csv.reader(out.splitlines()):
        i, uuid, name, mem, util = (v.strip() for v in row)
        if "RTX 4090" in name and int(mem) <= 128 and int(util) == 0 and uuid not in busy and int(i) not in reserved:
            out_ids.append(int(i))
    collisions, cooling = {}, set()
    for record in JOBS.values():
        reason = record["run"] / "recovery_reason.json"
        if reason.is_file() and record["launch"]:
            data = read(reason)
            if data["classification"] != "infrastructure_resource_contention":
                continue
            gpu = record["launch"]["gpu"]
            collisions[gpu] = collisions.get(gpu, 0) + 1
            if record["result"] and time.time() - record["result"].get("finished_unix", 0) < 180:
                cooling.add(gpu)
    return sorted((i for i in out_ids if i not in cooling), key=lambda i: (collisions.get(i, 0), -i))


def new_run(ident):
    date = dt.datetime.now().strftime("%Y%m%d")
    for i in range(1, 1000):
        path = E / f"goal03_{ident}_{date}_{i:03d}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            pass
    raise RuntimeError("No free RUN number")


# Observed complete branch footprint is 5.7 GiB, with 3 GiB retained for the shared volume.
TRAIN_BYTES = 6 << 30
SHARED_HEADROOM = 3 << 30


def free_bytes():
    v = os.statvfs(E)
    return v.f_bavail * v.f_frsize


def outstanding_training_bytes():
    total = 0
    for record in ACTIVE.values():
        spec = record["spec"]
        if spec["kind"] != "train" or spec["smoke"]:
            continue
        used_bytes = sum(p.stat().st_size for p in (record["run"] / "outputs").rglob("*") if p.is_file())
        total += max(0, TRAIN_BYTES - used_bytes)
    return total


def launch(spec, gpu):
    ident = spec["id"]
    if (spec["kind"] == "train" and not spec["smoke"] and
            (spec["seed_label"] != "s1" or spec["mode"] in ("G", "C2"))):
        available = free_bytes()
        if spec["seed_label"] == "s1" and spec["mode"] in ("G", "C2"):
            required = 3 * int(0.90 * (1 << 30)) + int(1.25 * (1 << 30))
        else:
            required = TRAIN_BYTES + outstanding_training_bytes() + SHARED_HEADROOM
        log("training_storage_preflight", id=ident, available_bytes=available, required_bytes=required)
        if available < required:
            raise RuntimeError(f"Insufficient shared storage before {ident}: {available} < {required}")
    run = new_run(ident)
    if ident in RESUME:
        prior = RESUME[ident]
        assert spec["kind"] == "eval" and prior["spec"]["checkpoint_sha256"] == spec["checkpoint_sha256"]
        spec = dict(spec, resume_from=str(prior["run"]),
                    resume_from_result_sha256=sha(prior["run"] / "job_result.json"))
    spec = dict(spec, protocol_sha256=sha(CODE / "protocol_goal03.json"),
                code_manifest_sha256=sha(CODE / "code_manifest.sha256"))
    write(run / "job_spec.json", spec)
    env = os.environ.copy()
    env.update(VLA_EXCLUDE_GPU_INDICES=",".join(str(i) for i in range(32) if i != gpu),
               GPU_SNAPSHOT_FILE="gpu_snapshot.json", PYTHONDONTWRITEBYTECODE="1")
    with (run / "gpu_preflight.log").open("x", encoding="utf-8") as f:
        rc = subprocess.run(["/usr/bin/python3", "-B", str(CODE / "select_gpu_reference.py"), str(run)],
                            env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc:
        write(run / "job_result.json", {"status": "PREFLIGHT_FAILED", "exit_code": rc, "gpu_wall_seconds": 0})
        raise RuntimeError(f"GPU preflight failed for {ident}: {run}")
    selected = read(run / "gpu_snapshot.json")["selected"]["index"]
    assert selected == gpu
    started = time.time()
    with (run / "command.log").open("x", encoding="utf-8") as f:
        p = subprocess.Popen(["/usr/bin/python3", "-B", str(CODE / "job_runner_goal03.py"), str(run)],
                             cwd=CODE, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                             start_new_session=True)
    launch_info = {"pid": p.pid, "process_start_ticks": proc_ticks(p.pid), "gpu": gpu, "started_unix": started}
    write(run / "launch.json", launch_info)
    record = dict(run=run, spec=spec, result=None, launch=launch_info)
    JOBS[ident] = ACTIVE[ident] = record
    log("launched", id=ident, run=str(run), gpu=gpu, pid=p.pid)


def refresh():
    for ident, r in list(ACTIVE.items()):
        path = r["run"] / "job_result.json"
        if path.is_file():
            r["result"] = read(path)
            del ACTIVE[ident]
            log("finished", id=ident, status=r["result"]["status"],
                gpu_hours=r["result"]["gpu_wall_seconds"] / 3600)
        elif not live(r["launch"]["pid"], r["launch"]["process_start_ticks"]):
            raise RuntimeError(f"Lost live job {ident} without result; preserve and inspect {r['run']}")


def stop_for_budget():
    for r in ACTIVE.values():
        run, spec = r["run"], r["spec"]
        if spec["kind"] == "eval":
            (run / "STOP_REQUESTED").touch(exist_ok=True)
        else:
            pidfile = run / "worker.pid"
            if pidfile.is_file():
                pid = int(pidfile.read_text().strip())
                try:
                    proc = Path(f"/proc/{pid}")
                    env = (proc / "environ").read_bytes()
                    cmd = (proc / "cmdline").read_bytes()
                    if proc.stat().st_uid == os.getuid() and str(pidfile).encode() in env and b"finetune_goal03.py" in cmd:
                        os.kill(pid, signal.SIGTERM)
                except (FileNotFoundError, ProcessLookupError):
                    pass
    log("budget_stop_requested", gpu_hours=used() / 3600)


def retire_contention(ident, record):
    run, result = record["run"], record["result"]
    if not result or result["status"] != "FAILED":
        return False
    if record["spec"]["kind"] == "eval":
        command_log = (run / "command.log").read_text(encoding="utf-8", errors="replace")
        if "ModuleNotFoundError: No module named 'resume_eval_goal03'" in command_log:
            assert record["spec"].get("resume_from")
            assert record["spec"]["code_manifest_sha256"] != sha(CODE / "code_manifest.sha256")
            reason = {"classification": "infrastructure_implementation", "resume_episodes": False,
                      "evidence": "Isolated Python mode excluded the local resume helper.",
                      "failed_result_sha256": sha(run / "job_result.json"),
                      "action": "Retry with corrected isolated import, retaining the last valid episode source."}
            write(run / "recovery_reason.json", reason)
            del JOBS[ident]
            JOBS[ident + "__attempt__" + run.name] = record
            log("implementation_attempt_preserved", id=ident, run=str(run))
            return True
        path = run / "logs/eval.log"
        if not path.is_file():
            return False
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        markers = ("Foreign GPU compute process detected", "Another compute process appeared on the selected GPU",
                   "GPU contention; stop before next episode", "GPU contention was detected")
        matches = [line.strip() for line in lines if any(m in line for m in markers)]
        base = run / ("trained" if record["spec"]["benchmark"] == "spatial" else "trained/perturbed")
        episodes = [read(p) for p in (base / "episodes").glob("*.json")]
        for ep in episodes:
            if ep.get("episode_status", ep.get("status")) == "infrastructure_error":
                error = str(ep.get("error", ""))
                matches.extend(m for m in markers if m in error)
        if not matches:
            return False
        complete = [r for r in episodes if r.get("episode_status", r.get("status")) == "complete"]
        assert len({r["goal02_episode_id"] for r in complete}) == len(complete)
        # Failed attempts retain all completed episodes. The per-GPU cooldown
        # and the total GPU-hour budget bound further retries.
        reason = {"classification": "infrastructure_resource_contention", "evidence": matches[-1],
                  "resume_episodes": True, "completed_episodes": len(complete),
                  "failed_result_sha256": sha(run / "job_result.json"),
                  "action": "Resume only missing episodes in a new RUN. Preserve completed outcomes and failed attempts."}
        write(run / "recovery_reason.json", reason)
        RESUME[ident] = record
        del JOBS[ident]
        JOBS[ident + "__attempt__" + run.name] = record
        log("evaluation_contention_preserved", id=ident, run=str(run), completed=len(complete))
        return True
    if record["spec"]["kind"] != "train":
        return False
    lines = (run / "command.log").read_text(encoding="utf-8", errors="replace").replace("\r", "\n").splitlines()
    matches = [line for line in lines if "Received signal foreign GPU process(es)" in line]
    stopped = [line for line in lines if "Safe stop completed at optimizer update" in line]
    if len(matches) != 1 or len(stopped) != 1:
        return False
    count = sum(r["spec"]["id"] == ident and (r["run"] / "recovery_reason.json").is_file()
                for r in JOBS.values())
    if count >= 3:
        raise RuntimeError(f"Repeated GPU contention for {ident}; inspect available GPUs.")
    reason = {"classification": "infrastructure_resource_contention", "evidence": matches[0],
              "safe_stop": stopped[0], "failed_result_sha256": sha(run / "job_result.json"),
              "action": "Retry from the identical verified 3000 state. Preserve this stopped checkpoint and charge all GPU time."}
    write(run / "recovery_reason.json", reason)
    del JOBS[ident]
    JOBS[ident + "__attempt__" + run.name] = record
    log("contention_attempt_preserved", id=ident, run=str(run), evidence=matches[0])
    return True


def available_slots():
    # Recent conflicts favor one active project GPU until the shared pool settles.
    for r in JOBS.values():
        reason = r["run"] / "recovery_reason.json"
        if reason.is_file() and r["result"]:
            if read(reason).get("classification") == "infrastructure_resource_contention":
                if time.time() - r["result"].get("finished_unix", 0) < 1800:
                    return 1
    return CFG["max_concurrent_gpu_jobs"]


def run_many(specs, label):
    state("RUNNING", phase=label, gpu_hours=used() / 3600, active=list(ACTIVE))
    pending = []
    target_ids = {spec["id"] for spec in specs}
    for spec in specs:
        previous = JOBS.get(spec["id"])
        if previous and previous["result"]:
            if previous["result"]["status"] != "COMPLETE":
                if retire_contention(spec["id"], previous):
                    pending.append(spec)
                else:
                    raise RuntimeError(f"Previous failed job needs diagnosis: {previous['run']}")
        elif not previous:
            pending.append(spec)
    stopping = False
    while pending or any(k in ACTIVE for k in target_ids):
        refresh()
        for ident, r in list(JOBS.items()):
            if "__attempt__" in ident:
                continue
            if r["result"] and r["result"]["status"] != "COMPLETE":
                if ident in target_ids and retire_contention(ident, r):
                    pending.append(next(s for s in specs if s["id"] == ident))
                    continue
                raise RuntimeError(f"Job failed, inspect before retry: {r['run']}")
        if used() >= LIMIT - 540 and ACTIVE:
            if not stopping:
                stop_for_budget()
                stopping = True
            pending.clear()
        if stopping and not ACTIVE:
            raise RuntimeError("Budget safety stop")
        slots = available_slots()
        if pending and not stopping and len(ACTIVE) < slots:
            available = free_gpus()
            for gpu in available[:max(0, slots - len(ACTIVE))]:
                if not pending:
                    break
                spec = pending.pop(0)
                if used() + spec["estimate_hours"] * 3600 * (1 + RESERVE) > LIMIT:
                    raise RuntimeError(f"Insufficient budget for complete job {spec['id']}")
                launch(spec, gpu)
        state("WAITING_GPU" if pending and not ACTIVE else "RUNNING", phase=label,
              gpu_hours=used() / 3600, active=list(ACTIVE), pending=[s["id"] for s in pending])
        if pending or any(k in ACTIVE for k in target_ids):
            time.sleep(20 if ACTIVE else 60)
    refresh()
    log("phase_complete", phase=label, gpu_hours=used() / 3600)


def train(seed, branch, smoke=False):
    return {"id": f"{seed}_{branch.lower()}_{'smoke_v3' if smoke else 'train'}", "kind": "train",
            "seed": CFG["seeds"][seed.upper()], "seed_label": seed, "mode": branch, "smoke": smoke,
            "estimate_hours": EST["smoke" if smoke else "train"]}


def checkpoint(seed, branch, step):
    if seed == "s0":
        with (E / "goal02_delivery_20261217_001/checkpoint_registry.csv").open(encoding="utf-8-sig", newline="") as f:
            row = next(r for r in csv.DictReader(f) if r["branch"] == branch and int(r["step"]) == step)
        path, digest = row["checkpoint"], row["manifest_sha256"]
    else:
        r = JOBS[f"{seed}_{branch.lower()}_train"]
        assert r["result"] and r["result"]["status"] == "COMPLETE"
        checks = read(r["run"] / "validation.json")["checkpoints"]
        item = next(x for x in checks if x["step"] == step)
        path, digest = item["path"], item["manifest_sha256"]
    assert sha(Path(path) / "checksums.sha256") == digest
    return path, digest


def evaluation(seed, branch, step, bench, split):
    ck, digest = checkpoint(seed, branch, step)
    return {"id": f"{seed}_{branch.lower()}_{step}_{bench}_{split}", "kind": "eval",
            "seed_label": seed, "mode": branch, "step": step, "model": f"{seed}_{branch}_{step}",
            "benchmark": bench, "split": split, "checkpoint": ck, "checkpoint_sha256": digest,
            "evaluation_manifest_sha256": CFG["evaluation_manifest_sha256"],
            "estimate_hours": EST[f"{bench}_{split}"]}


def evals(seed, branches, steps, splits):
    return [evaluation(seed, branch, step, bench, split)
            for branch in branches for step in steps for split in splits for bench in ("spatial", "plus")]


def cost(specs):
    return sum(s["estimate_hours"] for s in specs if s["id"] not in JOBS) * 3600


def gate(label, estimate, reserve_core=0):
    remaining = LIMIT - used()
    compute_allowed = (estimate + reserve_core) * (1 + RESERVE) <= remaining
    groups = {"P3_G_C2": ("s1_g_train", "s1_c2_train"),
              "P3_G_only": ("s1_g_train",), "P4_S2_pair": ("s2_c0_train", "s2_c1_train")}
    storage = {}
    storage_allowed = True
    if label in groups:
        missing = [k for k in groups[label] if not (k in JOBS and JOBS[k]["result"] and
                   JOBS[k]["result"]["status"] == "COMPLETE")]
        if label in ("P3_G_C2", "P3_G_only"):
            # Three complete lossless delta checkpoints per new branch.
            needed = len(missing) * 3 * int(0.90 * (1 << 30)) + (int(1.25 * (1 << 30)) if missing else 0)
        else:
            needed = len(missing) * TRAIN_BYTES + (SHARED_HEADROOM if missing else 0)
        available = free_bytes()
        storage_allowed = available >= needed
        storage = {"storage_available_bytes": available, "storage_required_bytes": needed,
                   "storage_basis": "P3: three 0.90 GiB lossless deltas per branch plus 1.25 GiB headroom; other phases use full checkpoint estimates"}
    allowed = compute_allowed and storage_allowed
    entry = dict(label=label, allowed=allowed, compute_allowed=compute_allowed, storage_allowed=storage_allowed,
                 remaining_hours=remaining / 3600, estimate_hours=estimate / 3600,
                 reserved_core_hours=reserve_core / 3600,
                 safety_margin_hours=RESERVE * (estimate + reserve_core) / 3600, **storage)
    GATES.append(entry)
    log("budget_gate", **entry)
    return allowed


def verify_matched_training(seed, branches):
    vals = [read(JOBS[f"{seed}_{b.lower()}_train"]["run"] / "validation.json") for b in branches]
    assert len({x["start"]["fingerprint_before"] for x in vals}) == 1
    assert len({x["sample_order_sha256"] for x in vals}) == 1
    log("matched_training_verified", seed=seed, branches=branches,
        initial_fingerprint=vals[0]["start"]["fingerprint_before"], sample_order_sha256=vals[0]["sample_order_sha256"])


def choose(seed, branches):
    path = CONTROL / f"{seed}_checkpoint_selection.json"
    if path.is_file():
        return read(path)["selected"]
    scores, inputs, selected = {}, {}, {}
    for branch in branches:
        scores[branch] = {}
        for step in (5000, 8000, 10000):
            rates = []
            for bench in ("spatial", "plus"):
                ident = f"{seed}_{branch.lower()}_{step}_{bench}_dev"
                run = JOBS[ident]["run"]
                base = run / ("trained" if bench == "spatial" else "trained/perturbed")
                paths = sorted((base / "episodes").glob("*.json"))
                rows = [read(p) for p in paths]
                rows = [r for r in rows if r.get("episode_status", r.get("status")) == "complete"]
                assert len(rows) == 100
                rates.append(sum(r["success"] for r in rows) / len(rows))
                inputs[ident] = {"run": str(run), "episode_file_hashes": {p.name: sha(p) for p in paths}}
            scores[branch][str(step)] = sum(rates) / 2
        selected[branch] = min((5000, 8000, 10000), key=lambda s: (-scores[branch][str(s)], s))
    write(path, {"seed": seed, "selected": selected, "dev_scores": scores, "dev_inputs": inputs,
                 "protocol_sha256": sha(CODE / "protocol_goal03.json"), "final_used": False})
    with (CONTROL / f"{seed}_checkpoint_selection.sha256").open("x") as f:
        f.write(f"{sha(path)}  {path.name}\n")
    log("selection_frozen", seed=seed, selected=selected, sha256=sha(path))
    return selected


def main():
    with (CONTROL / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scan()
        log("controller_started", pid=os.getpid(), existing_jobs=len(JOBS), gpu_hours=used() / 3600)
        # P1 reserves the worst-case P2 selection outcomes before training.
        if not any(k.startswith("s1_c0_train") and "__attempt__" not in k for k in JOBS):
            worst = 2 * EST["smoke"] + 2 * EST["train"] + 6 * (EST["spatial_dev"] + EST["plus_dev"]) \
                + 6 * (EST["spatial_final"] + EST["plus_final"])
            if not gate("P1_P2_core_worst_case", worst * 3600):
                raise RuntimeError("Core protocol exceeds estimated budget")
        run_many([train("s1", b, True) for b in ("C0", "C1")], "P1_smoke")
        smoke = [read(JOBS[f"s1_{b.lower()}_smoke_v3"]["run"] / "validation.json") for b in ("C0", "C1")]
        assert smoke[0]["start"]["fingerprint_before"] == smoke[1]["start"]["fingerprint_before"]
        assert smoke[0]["sample_order_sha256"] == smoke[1]["sample_order_sha256"]
        run_many([train("s1", b) for b in ("C0", "C1")], "P1_train")
        verify_matched_training("s1", ("C0", "C1"))
        run_many(evals("s1", ("C0", "C1"), (10000,), ("final",)), "P1_final")
        # Historical diagnostics may run only if the full P2 reserve remains.
        p2_worst = (6 * (EST["spatial_dev"] + EST["plus_dev"]) +
                    4 * (EST["spatial_final"] + EST["plus_final"])) * 3600
        hist_final = evals("s0", ("C0",), (8000,), ("final",))
        if gate("P0_C0_8k_final", cost(hist_final), p2_worst):
            run_many(hist_final, "P0_historical_C0")
        hist_dev = evals("s0", ("C1", "C2"), (8000,), ("dev",))
        if gate("P0_C1_C2_8k_dev", cost(hist_dev), p2_worst):
            run_many(hist_dev, "P0_historical_C1_C2")
        run_many(evals("s1", ("C0", "C1"), (5000, 8000, 10000), ("dev",)), "P2_dev")
        selected = choose("s1", ("C0", "C1"))
        needed = [evaluation("s1", b, step, bench, "final")
                  for b in ("C0", "C1") for step in sorted({8000, selected[b]} - {10000})
                  for bench in ("spatial", "plus")]
        if gate("P2_final", cost(needed)):
            run_many(needed, "P2_final")
        else:
            log("P2_final_unrun", reason="budget")
        p3_pair = (2 * (EST["smoke"] + EST["train"] + EST["plus_final"])) * 3600
        p3_g = (EST["smoke"] + EST["train"] + EST["plus_final"]) * 3600
        if gate("P3_G_C2", p3_pair):
            branches = ("G", "C2")
            run_many([train("s1", b, True) for b in branches], "P3_smoke")
            run_many([train("s1", b) for b in branches], "P3_train")
            verify_matched_training("s1", ("C0", "C1", "G", "C2"))
            run_many([evaluation("s1", b, 10000, "plus", "final") for b in branches], "P3_plus_final")
            spatial = [evaluation("s1", b, 10000, "spatial", "final") for b in branches]
            if gate("P3_spatial_final", cost(spatial)):
                run_many(spatial, "P3_spatial_final")
            else:
                log("P3_spatial_unrun", reason="budget")
        elif gate("P3_G_only", p3_g):
            run_many([train("s1", "G", True)], "P3_G_smoke")
            run_many([train("s1", "G")], "P3_G_train")
            verify_matched_training("s1", ("C0", "C1", "G"))
            run_many([evaluation("s1", "G", 10000, "plus", "final")], "P3_G_plus")
            log("P3_C2_unrun", reason="full pair exceeds compute or storage budget; see gates")
        else:
            log("P3_unrun", reason="compute or storage budget; see gates")
        p4 = (2 * (EST["smoke"] + EST["train"] + EST["spatial_final"] + EST["plus_final"])) * 3600
        if gate("P4_S2_pair", p4):
            run_many([train("s2", b, True) for b in ("C0", "C1")], "P4_smoke")
            run_many([train("s2", b) for b in ("C0", "C1")], "P4_train")
            verify_matched_training("s2", ("C0", "C1"))
            run_many(evals("s2", ("C0", "C1"), (10000,), ("final",)), "P4_final")
        else:
            log("P4_unrun", reason="compute or storage budget; see gates")
        state("EXPERIMENTS_FINISHED", gpu_hours=used() / 3600, gates=GATES)
        log("experiments_finished", gpu_hours=used() / 3600)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        detail = traceback.format_exc()
        state("NEEDS_DIAGNOSIS", gpu_hours=used() / 3600, active=list(ACTIVE), traceback=detail)
        log("controller_error", traceback=detail)
        raise
