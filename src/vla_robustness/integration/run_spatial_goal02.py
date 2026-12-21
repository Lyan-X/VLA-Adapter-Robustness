"""Serial, resumable paired evaluation using the pinned official run_episode."""

import argparse
import ctypes as C
import gzip
import hashlib
import json
import math
import os
import random
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from unittest.mock import patch


def offline_guard(event, args):
    if event == "socket.connect" and args[0].family in (socket.AF_INET, socket.AF_INET6):
        raise PermissionError("Paired evaluation is offline")


sys.addaudithook(offline_guard)

import numpy as np
import torch
# Initialize the selected evaluation model's CUDA context before slow CPU imports.
# The launcher has just verified that the single visible physical GPU is idle.
if torch.cuda.device_count() != 1:
    raise RuntimeError("Exactly one preflight-selected GPU must be visible")
torch.cuda.init()
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")
import imageio.v2 as imageio

from experiments.robot.libero import run_libero_eval as evaluation
from experiments.robot.libero.libero_utils import get_libero_env, get_libero_image, get_libero_wrist_image
from experiments.robot.robot_utils import set_seed_everywhere
from libero.libero import benchmark
from goal02_policy_loader import load_policy, sha256


def serial(value):
    if isinstance(value, np.ndarray):
        return serial(value.tolist())
    if isinstance(value, np.generic):
        return serial(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    return value if value is None or isinstance(value, (str, int, float, bool)) else repr(value)


def save_exclusive(path, value):
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    if path.exists():
        raise FileExistsError(path)
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(serial(value), stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def pci(value):
    match = re.search(r"([0-9a-f]{4}):([0-9a-f]{2}:[0-9a-f]{2}\.[0-7])", value.lower())
    return ":".join(match.groups()) if match else None


def cuda_pci():
    driver = C.CDLL("libcuda.so.1")
    buf = C.create_string_buffer(40)
    result = driver.cuDeviceGetPCIBusId(buf, len(buf), 0)
    if result:
        raise RuntimeError(f"cuDeviceGetPCIBusId failed: {result}")
    return pci(buf.value.decode())


def gpu_sampler(selected, output, stop, foreign, active):
    with Path(output).open("x", encoding="utf-8", buffering=1) as stream:
        while not stop.is_set():
            try:
                line = subprocess.check_output(
                    ["nvidia-smi", "-i", selected["uuid"], "--query-gpu=memory.used,utilization.gpu",
                     "--format=csv,noheader,nounits"], text=True, timeout=5
                )
                used, util = map(int, line.strip().split(","))
                raw_pids = subprocess.check_output(
                    ["nvidia-smi", "-i", selected["uuid"], "--query-compute-apps=pid",
                     "--format=csv,noheader,nounits"], text=True, timeout=5
                )
                pids = [int(x.strip()) for x in raw_pids.splitlines() if x.strip().isdigit()]
                rss = 0
                for row in Path("/proc/self/status").read_text().splitlines():
                    if row.startswith("VmRSS:"):
                        rss = int(row.split()[1])
                stream.write(json.dumps({"timestamp": time.time(), "pair_id": active[0], "memory_used_mib": used,
                                         "utilization_percent": util, "compute_pids": pids, "cpu_rss_kib": rss}) + "\n")
                if any(pid != os.getpid() for pid in pids):
                    foreign.set()
            except Exception as exc:
                stream.write(json.dumps({"timestamp": time.time(), "sampler_error": repr(exc)}) + "\n")
            stop.wait(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--policy", choices=("start", "trained", "spatial_pro"), required=True)
    parser.add_argument("--launch", type=int, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--minivlm", type=Path, required=True)
    args = parser.parse_args()
    run, policy_name = args.run, args.policy
    out = run / policy_name
    for subdir in ("episodes", "traces", "videos", "logs"):
        (out / subdir).mkdir(parents=True, exist_ok=True)
    plan = json.loads((run / "experiment_manifest.json").read_text(encoding="utf-8"))
    selected = json.loads((run / os.environ["GPU_SNAPSHOT_FILE"]).read_text(encoding="utf-8"))["selected"]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != selected["cuda_visible_devices"]:
        raise RuntimeError("CUDA visibility differs from the preflight selection")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or cuda_pci() != selected["canonical_pci"]:
        raise RuntimeError("CUDA device does not match the selected physical GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Selected GPU does not support BF16")
    set_seed_everywhere(7)
    checkpoint = Path(plan["policies"][policy_name]["checkpoint"])
    cfg = evaluation.GenerateConfig(pretrained_checkpoint=str(checkpoint), task_suite_name=plan["suite"],
        use_pro_version=True, use_film=False, use_l1_regression=True, use_proprio=True, use_minivlm=True,
        num_images_in_input=2, num_open_loop_steps=8, center_crop=True, unnorm_key=plan["normalization_key"])
    load_path = out / f"model_loading_attempt{args.launch:02d}.json"
    began_load = time.perf_counter()
    try:
        torch.cuda.reset_peak_memory_stats(0)
        if policy_name == "spatial_pro":
            from spatial_pro_loader import load_spatial_pro
            bundle = load_spatial_pro(checkpoint, cfg)
        else:
            bundle = load_policy(checkpoint, args.source_root, args.minivlm)
        torch.cuda.synchronize()
        load_report = dict(bundle["audit"], elapsed_seconds=time.perf_counter() - began_load,
                           cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                           physical_gpu_index=selected["index"], physical_gpu_uuid=selected["uuid"],
                           logical_device="cuda:0")
        save_exclusive(load_path, load_report)
    except Exception as exc:
        save_exclusive(load_path, {"status": "BLOCKED", "error": repr(exc), "traceback": traceback.format_exc(),
                                   "checkpoint": str(checkpoint), "elapsed_seconds": time.perf_counter() - began_load})
        raise

    model, head, proprio, processor = (bundle[k] for k in ("model", "head", "proprio", "processor"))
    evaluation.validate_config(cfg)
    if evaluation.TASK_MAX_STEPS[cfg.task_suite_name] != plan["policy_limit"] or cfg.num_steps_wait != 10:
        raise RuntimeError("Pinned evaluation protocol changed")
    suite = benchmark.get_benchmark_dict()[plan["suite"]]()
    stop, foreign, active = threading.Event(), threading.Event(), [None]
    thread = threading.Thread(target=gpu_sampler, args=(selected, out / "logs" / f"resource_attempt{args.launch:02d}.jsonl",
                              stop, foreign, active), daemon=True)
    thread.start()
    active_env = [None, None, None]
    checked_files = set()
    # The official baseline seeds once. Preserve RNG state across a safe resume.
    rng_dir = out / "rng_states"
    if plan.get("seed_policy") == "once":
        import pickle
        rng_dir.mkdir(exist_ok=True)


    def prefix(spec):
        return f"{spec['order']:03d}_task{spec['task_id']:02d}_state{spec['initial_state_id']:02d}"

    def committed(spec):
        found = []
        for path in sorted((out / "episodes").glob(prefix(spec) + "_try*.json")):
            value = json.loads(path.read_text(encoding="utf-8"))
            if value["episode_status"] == "complete":
                found.append(value)
        if len(found) > 1:
            raise RuntimeError(f"Duplicate completed outcome: {prefix(spec)}")
        return found[0] if found else None

    if plan.get("seed_policy") == "once":
        prior = [(spec, committed(spec)) for spec in plan["planned"]]
        present = [(spec, value) for spec, value in prior if value is not None]
        if present:
            if [spec["order"] for spec, _ in present] != [spec["order"] for spec in plan["planned"][:len(present)]]:
                raise RuntimeError("Official baseline cannot resume a noncontiguous prefix")
            with (out / present[-1][1]["rng_checkpoint"]).open("rb") as stream:
                state = pickle.load(stream)  # Only load checkpoints generated in this run.
            random.setstate(state["python"]); np.random.set_state(state["numpy"])
            torch.set_rng_state(state["torch_cpu"]); torch.cuda.set_rng_state_all(state["torch_cuda"])

    def execute(spec, attempt):
        task_id = spec["task_id"]
        name = f"{prefix(spec)}_try{attempt:02d}"
        trace_path = out / "traces" / f"{name}.jsonl.gz"
        result_path = out / "episodes" / f"{name}.json"
        started = time.perf_counter()
        errors, queries, feedback, frames = [], [], [], []
        staged = deque()
        prepared = None
        context = "initialization"
        env_step_seconds = render_log_seconds = 0.0
        raw_env = None
        torch.cuda.reset_peak_memory_stats(0)
        with gzip.open(trace_path, "xt", encoding="utf-8", compresslevel=6) as trace:
            def event(kind, **values):
                trace.write(json.dumps(serial({"type": kind, **values}), ensure_ascii=False, allow_nan=False) + "\n")

            def record_observation(obs, label):
                nonlocal render_log_seconds
                stamp = time.perf_counter()
                left, right = get_libero_image(obs), get_libero_wrist_image(obs)
                for image in (left, right):
                    if image.shape != (256, 256, 3) or image.dtype != np.uint8 or float(image.std()) < 2:
                        raise ValueError("Invalid EGL RGB observation")
                frames.append(np.concatenate((left, right), axis=1).copy())
                robot = {key: np.asarray(obs[key]).copy() for key in
                         ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")}
                if not all(np.isfinite(value).all() for value in robot.values()):
                    raise ValueError("Nonfinite robot observation")
                base = raw_env.env
                objects = {name: np.asarray(base.sim.data.body_xpos[index]).copy()
                           for name, index in getattr(base, "obj_body_id", {}).items()}
                event("observation", label=label, sim_time=float(base.sim.data.time), robot=robot,
                      object_world_xyz=objects, rgb_shape=[256, 256, 3], frame_id=len(frames) - 1)
                render_log_seconds += time.perf_counter() - stamp

            real_query, real_process, real_log = evaluation.get_action, evaluation.process_action, evaluation.log_message

            def query(*pos, **kw):
                nonlocal context
                context = "inference"
                if foreign.is_set():
                    raise RuntimeError("Another compute process appeared on the selected GPU")
                if staged:
                    raise RuntimeError("Action queue instrumentation is out of sync")
                obs = pos[2]
                state = np.asarray(obs["state"]).copy()
                images = [np.asarray(obs[key]) for key in ("full_image", "wrist_image")]
                if state.shape != (8,) or not np.isfinite(state).all():
                    raise ValueError("Invalid proprioception input")
                if any(im.shape != (224, 224, 3) or im.dtype != np.uint8 for im in images):
                    raise ValueError("Invalid policy RGB input")
                image_hashes = [hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest() for im in images]
                torch.cuda.synchronize()
                stamp = time.perf_counter()
                chunk = real_query(*pos, **kw)
                torch.cuda.synchronize()
                latency = (time.perf_counter() - stamp) * 1000
                array = np.asarray(chunk)
                if array.shape != (8, 7) or not np.isfinite(array).all():
                    raise ValueError("Invalid Action Chunk")
                qid = len(queries)
                item = {"query_id": qid, "latency_ms": latency, "chunk": array.copy(),
                        "proprio": state, "rgb_sha256": image_hashes,
                        "continuous_rows_requiring_official_clip": int(np.any(np.abs(array[:, :6]) > 1, axis=1).sum())}
                queries.append(item)
                event("query", **item)
                staged.extend((qid, i) for i in range(8))
                return chunk

            def process(action, family):
                nonlocal prepared, context
                context = "action_processing"
                raw = np.asarray(action).copy()
                converted = real_process(action, family)
                qid, index = staged.popleft()
                prepared = {"query_id": qid, "chunk_index": index, "raw": raw, "processed": np.asarray(converted).copy()}
                return converted

            def log_message(message, log_file=None):
                if str(message).startswith("Episode error:"):
                    errors.append({"stage": context, "message": str(message), "traceback": traceback.format_exc()})
                    event("exception", **errors[-1])
                return real_log(message, log_file)

            class Proxy:
                def reset(self):
                    obs = raw_env.reset()
                    event("reset", sim_time=float(raw_env.env.sim.data.time))
                    return obs

                def set_init_state(self, state):
                    obs = raw_env.set_init_state(state)
                    record_observation(obs, "official_initial_state")
                    return obs

                def step(self, action):
                    nonlocal prepared, context, env_step_seconds
                    context = "environment_step"
                    if foreign.is_set():
                        raise RuntimeError("Another compute process appeared on the selected GPU")
                    vector = np.asarray(action, dtype=float)
                    n = len(feedback) + 1
                    phase = "stabilization" if n <= cfg.num_steps_wait else "policy"
                    meta, prepared = prepared, None
                    if vector.shape != (7,) or not np.isfinite(vector).all() or vector[-1] not in (-1., 0., 1.):
                        raise ValueError("Invalid action at environment boundary")
                    if phase == "policy" and (meta is None or not np.array_equal(vector, meta["processed"])):
                        raise ValueError("Action queue instrumentation mismatch")
                    before = float(raw_env.env.sim.data.time)
                    event("action_attempt", step=n, phase=phase, action=vector, queue=meta)
                    stamp = time.perf_counter()
                    obs, reward, done, info = raw_env.step(action)
                    env_step_seconds += time.perf_counter() - stamp
                    after = float(raw_env.env.sim.data.time)
                    predicate = bool(raw_env.check_success())
                    entry = {"step": n, "phase": phase, "action": vector, "queue": meta, "reward": float(reward),
                             "done": bool(done), "predicate": predicate, "info": info,
                             "sim_time_before": before, "sim_time_after": after}
                    feedback.append(entry)
                    event("feedback", **entry)
                    if not np.isfinite(reward) or bool(done) != predicate or abs(after - before - .05) > 1e-7:
                        raise ValueError("Unexpected official environment feedback")
                    record_observation(obs, f"after_{n:03d}")
                    return obs, reward, done, info

            success = None
            try:
                if plan.get("seed_policy") != "once":
                    set_seed_everywhere(spec["pair_seed"])
                if active_env[0] is None or active_env[1] != task_id:
                    if active_env[0] is not None:
                        active_env[0].close()
                    active_env[0], active_env[2] = get_libero_env(suite.get_task(task_id), cfg.model_family,
                                                                resolution=cfg.env_img_res)
                    active_env[1] = task_id
                raw_env = active_env[0]
                raw_env.seed(spec["environment_seed"])
                task = suite.get_task(task_id)
                state = np.asarray(suite.get_task_init_states(task_id)[spec["initial_state_id"]]).copy()
                if hashlib.sha256(np.ascontiguousarray(state).tobytes()).hexdigest() != spec["state_array_sha256"]:
                    raise ValueError("Initial state hash changed")
                for file_key, hash_key in (("bddl", "bddl_sha256"), ("state_file", "state_file_sha256")):
                    key = (spec[file_key], spec[hash_key])
                    if key not in checked_files:
                        if sha256(spec[file_key]) != spec[hash_key]:
                            raise ValueError(f"Asset hash changed: {spec[file_key]}")
                        checked_files.add(key)
                if task.language != spec["instruction"] or active_env[2] != spec["instruction"]:
                    raise ValueError("Task instruction changed")
                obj, ctrl = raw_env.env, raw_env.env.robots[0].controller
                if (obj.action_dim != 7 or ctrl.name != "OSC_POSE" or not ctrl.use_delta or
                    obj.control_freq != 20 or "egl" not in type(obj.sim._render_context_offscreen.gl_ctx).__module__.lower()):
                    raise ValueError("Unexpected controller or EGL configuration")
                event("initialization", pair_id=spec["pair_id"], pair_seed=spec["pair_seed"],
                      environment_seed=spec["environment_seed"], state_sha256=spec["state_array_sha256"],
                      instruction=spec["instruction"])
                with patch.object(evaluation, "get_action", side_effect=query), \
                     patch.object(evaluation, "process_action", side_effect=process), \
                     patch.object(evaluation, "log_message", side_effect=log_message):
                    success, _ = evaluation.run_episode(cfg, Proxy(), spec["instruction"], model,
                        evaluation.get_image_resize_size(cfg), processor=processor, action_head=head,
                        proprio_projector=proprio, initial_state=state)
                if not errors and (not feedback or bool(success) != feedback[-1]["predicate"] or
                                   (not success and len(feedback) != plan["policy_limit"] + cfg.num_steps_wait)):
                    raise ValueError("Official success or horizon mismatch")
            except Exception as exc:
                errors.append({"stage": context, "message": repr(exc), "traceback": traceback.format_exc()})
                event("exception", **errors[-1])
            event("episode_end", success=success if not errors else None, errors=errors)

        status = "infrastructure_error" if errors else "complete"
        video, video_error = None, None
        if frames:
            outcome = "infra" if errors else ("success" if success else "failure")
            video_dir = out / "videos"
            wanted = errors or not any(video_dir.glob(f"task{task_id:02d}_{outcome}_*.mp4"))
            if wanted:
                video_path = video_dir / f"task{task_id:02d}_{outcome}_{name}.mp4"
                try:
                    if video_path.exists():
                        raise FileExistsError(video_path)
                    with imageio.get_writer(str(video_path), fps=20, codec="libx264", macro_block_size=1,
                                            pixelformat="yuv420p", ffmpeg_log_level="warning") as writer:
                        for frame in frames:
                            writer.append_data(frame)
                    video = str(video_path.relative_to(out))
                except Exception as exc:
                    video_error = repr(exc)
        latencies = [q["latency_ms"] for q in queries]
        policy_steps = sum(item["phase"] == "policy" for item in feedback)
        last = feedback[-1] if feedback else {}
        result = dict(spec, policy=policy_name, attempt=attempt, episode_status=status,
            success=bool(success) if not errors else None, reward=last.get("reward"), done=last.get("done"),
            terminal_predicate=last.get("predicate"), episode_length=policy_steps,
            executed_action_count=len(feedback), inference_count=len(queries), action_chunk_count=len(queries),
            inference_latency_ms=latencies, p50_latency_ms=float(np.percentile(latencies, 50)) if latencies else None,
            p95_latency_ms=float(np.percentile(latencies, 95)) if latencies else None,
            gpu_id=selected["index"], torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
            torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(0), wall_seconds=time.perf_counter() - started,
            environment_step_seconds=env_step_seconds, render_log_seconds=render_log_seconds,
            trace=str(trace_path.relative_to(out)), video=video, video_error=video_error,
            errors=errors, failure_category=("other" if not errors and not success else None))
        if status == "complete" and plan.get("seed_policy") == "once":
            rng_path = rng_dir / f"{name}.pkl"
            state = {"python": random.getstate(), "numpy": np.random.get_state(),
                     "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all()}
            with rng_path.open("xb") as stream:
                pickle.dump(state, stream, protocol=pickle.HIGHEST_PROTOCOL)
            result["rng_checkpoint"] = str(rng_path.relative_to(out))
        save_exclusive(result_path, result)
        return result

    try:
        for spec in plan["planned"]:
            if (run / 'STOP_REQUESTED').exists(): raise RuntimeError('Requested safe stop between episodes')
            if committed(spec) is not None:
                continue
            if foreign.is_set():
                raise RuntimeError("Stopping before next episode because GPU contention was detected")
            attempts = list((out / "traces").glob(prefix(spec) + "_try*.jsonl.gz"))
            attempt = len(attempts) + 1
            active[0] = spec["pair_id"]
            print("START_EP", policy_name, spec["pair_id"], "attempt", attempt, flush=True)
            result = execute(spec, attempt)
            active[0] = None
            print("END_EP", policy_name, spec["pair_id"], result["episode_status"],
                  result["episode_length"], result["inference_count"], flush=True)
            if result["episode_status"] != "complete":
                raise RuntimeError("Infrastructure failure preserved; inspect evidence before resuming")
    finally:
        stop.set()
        thread.join(timeout=12)
        if active_env[0] is not None:
            active_env[0].close()
    completed = [committed(spec) for spec in plan["planned"]]
    if not all(completed):
        raise RuntimeError("Evaluation stopped before all planned episodes completed")
    save_exclusive(out / f"summary_attempt{args.launch:02d}.json", {
        "status": "complete", "policy": policy_name, "episodes": len(completed),
        "checkpoint": str(checkpoint),
    })


if __name__ == "__main__":
    main()
