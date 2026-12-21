"""Run registered clean or official LIBERO-Plus episodes with the VLA evaluation loop."""

import argparse
import gzip
import hashlib
import json
import os
import socket
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from unittest.mock import patch


def offline(event, args):
    if event == "socket.connect" and args[0].family in (socket.AF_INET, socket.AF_INET6):
        raise PermissionError("Evaluation is offline")


sys.addaudithook(offline)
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
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from libero.libero.envs import bddl_base_domain as libero_domain
# The pinned implementation hardcodes its scene root in this module.
# Redirect that single root to the verified, process-local asset overlay.
overlay_root = Path(os.environ["VLA_PLUS_OVERLAY"])
assert (overlay_root / 'assets/scenes/libero_tabletop_base_style.xml').is_file()
libero_domain.DIR_PATH = str(overlay_root / 'envs')
from experiments.robot.libero import run_libero_eval as evaluation
from experiments.robot.libero.libero_utils import get_libero_image, get_libero_wrist_image
from experiments.robot.robot_utils import set_seed_everywhere
from run_paired_eval_v3 import cuda_pci, gpu_sampler, save_exclusive, serial, sha256
from policy_loader_v4 import load_policy


from spatial_pro_loader import load_spatial_pro as spatial_pro


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--prep", type=Path, required=True)
    p.add_argument("--policy", choices=("spatial_pro", "trained"), required=True)
    p.add_argument("--condition", choices=("clean", "perturbed"), required=True)
    p.add_argument("--launch", type=int, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--minivlm", type=Path, required=True)
    p.add_argument("--trained", type=Path, required=True)
    p.add_argument("--spatial-pro", type=Path, required=True)
    a = p.parse_args()
    out = a.run / a.policy / a.condition
    for d in ("episodes", "traces", "videos", "logs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    plan = json.loads((a.prep / "experiment_manifest.json").read_text())
    inventory_path = Path(os.environ["VLA_PLUS_INVENTORY"])
    task_inventory = {x['order']: x for x in json.loads(inventory_path.read_text())['task_bddl']}
    preflight = json.loads((a.prep / "registry_preflight.json").read_text())
    assert preflight["status"] == "PASS"
    state_hashes = {r["order"]: r["state_sha256"] for r in preflight["entries"]}
    selected = json.loads((a.run / os.environ["GPU_SNAPSHOT_FILE"]).read_text())["selected"]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == selected["cuda_visible_devices"]
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1 and cuda_pci() == selected["canonical_pci"]
    assert torch.cuda.is_bf16_supported()
    cfg = evaluation.GenerateConfig(pretrained_checkpoint=str(a.spatial_pro if a.policy == "spatial_pro" else a.trained),
        task_suite_name="libero_spatial", use_pro_version=True, use_film=False, use_l1_regression=True,
        use_proprio=True, use_minivlm=True, num_images_in_input=2, num_open_loop_steps=8, center_crop=True,
        unnorm_key="libero_spatial_no_noops")
    evaluation.validate_config(cfg)
    assert evaluation.TASK_MAX_STEPS[cfg.task_suite_name] == 220 and cfg.num_steps_wait == 10
    set_seed_everywhere(7)
    stamp = time.perf_counter()
    try:
        torch.cuda.reset_peak_memory_stats()
        bundle = spatial_pro(a.spatial_pro, cfg) if a.policy == "spatial_pro" else load_policy(a.trained, a.source, a.minivlm)
        torch.cuda.synchronize()
        save_exclusive(out / f"model_loading_attempt{a.launch:02d}.json", dict(bundle["audit"],
            elapsed_seconds=time.perf_counter()-stamp, physical_gpu=selected["index"],
            peak_allocated_bytes=torch.cuda.max_memory_allocated()))
    except Exception as exc:
        save_exclusive(out / f"model_loading_attempt{a.launch:02d}.json",
                       {"status": "BLOCKED", "error": repr(exc), "traceback": traceback.format_exc()})
        raise
    model, head, proprio, processor = (bundle[k] for k in ("model", "head", "proprio", "processor"))
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    specs = plan[a.condition]
    stop, foreign, active = threading.Event(), threading.Event(), [None]
    thread = threading.Thread(target=gpu_sampler, args=(selected, out / "logs" / f"resource_attempt{a.launch:02d}.jsonl",
                              stop, foreign, active), daemon=True)
    thread.start()

    def completed(index):
        found = []
        for f in sorted((out / "episodes").glob(f"{index:03d}_try*.json")):
            r = json.loads(f.read_text())
            if r["status"] == "complete":
                found.append(r)
        assert len(found) <= 1, f"Duplicate completed episode {index}"
        return found[0] if found else None

    def execute(index, spec, attempt):
        name = f"{index:03d}_try{attempt:02d}"
        trace_path = out / "traces" / (name + ".jsonl.gz")
        queries, feedback, frames, queue = [], [], [], deque()
        prepared, env, error, success = None, None, None, None
        env_step_seconds = 0.0
        start = time.perf_counter()
        with gzip.open(trace_path, "xt", encoding="utf-8", compresslevel=6) as trace:
            def event(kind, **kw):
                trace.write(json.dumps(serial({"type": kind, **kw}), ensure_ascii=False, allow_nan=False) + "\n")

            def observe(obs):
                images = [get_libero_image(obs), get_libero_wrist_image(obs)]
                assert all(im.shape == (256,256,3) and im.dtype == np.uint8 for im in images)
                if any(float(im.std()) < 2 for im in images):
                    raise ValueError("Blank or invalid camera image")
                frames.append(np.concatenate(images, axis=1).copy())
                event("observation", sim_time=float(env.env.sim.data.time), frame=len(frames)-1,
                      robot={k: np.asarray(obs[k]) for k in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")})

            real_query, real_process, real_log = evaluation.get_action, evaluation.process_action, evaluation.log_message

            def query(*pos, **kw):
                if foreign.is_set():
                    raise RuntimeError("Foreign GPU compute process detected")
                assert not queue
                obs = pos[2]
                assert np.asarray(obs["state"]).shape == (8,) and np.isfinite(obs["state"]).all()
                torch.cuda.synchronize(); stamp = time.perf_counter()
                chunk = np.asarray(real_query(*pos, **kw))
                torch.cuda.synchronize(); elapsed = (time.perf_counter()-stamp)*1000
                assert chunk.shape == (8,7) and np.isfinite(chunk).all()
                qid = len(queries); queries.append(elapsed)
                queue.extend((qid, j, chunk[j].copy()) for j in range(8))
                event("query", query_id=qid, latency_ms=elapsed, chunk=chunk, proprio=obs["state"],
                      rgb_sha256=[hashlib.sha256(np.ascontiguousarray(obs[k]).tobytes()).hexdigest()
                                  for k in ("full_image", "wrist_image")])
                return chunk

            def process(action, family):
                nonlocal prepared
                qid, j, expected = queue.popleft()
                assert np.array_equal(action, expected)
                result = real_process(action, family)
                prepared = {"query_id": qid, "chunk_index": j, "raw": expected, "processed": np.asarray(result).copy()}
                return result

            def log(message, log_file=None):
                nonlocal error
                if str(message).startswith("Episode error:"):
                    error = traceback.format_exc() + "\n" + str(message)
                    event("exception", traceback=error)
                return real_log(message, log_file)

            class Proxy:
                def reset(self):
                    return env.reset()

                def set_init_state(self, state):
                    obs = env.set_init_state(state); observe(obs); return obs

                def step(self, action):
                    nonlocal prepared, env_step_seconds
                    if foreign.is_set():
                        raise RuntimeError("Foreign GPU compute process detected")
                    vector = np.asarray(action)
                    assert vector.shape == (7,) and np.isfinite(vector).all()
                    n = len(feedback) + 1
                    if n > 10:
                        assert prepared is not None and np.array_equal(vector, prepared["processed"])
                    before = float(env.env.sim.data.time)
                    event("action_attempt", step=n, action=vector, queue=prepared)
                    stamp = time.perf_counter()
                    obs, reward, done, info = env.step(action)
                    env_step_seconds += time.perf_counter() - stamp
                    predicate = bool(env.check_success())
                    assert bool(done) == predicate and np.isfinite(reward)
                    entry = {"step": n, "phase": "stabilization" if n <= 10 else "policy", "action": vector,
                             "queue": prepared, "reward": float(reward), "done": bool(done), "predicate": predicate,
                             "sim_time_before": before, "sim_time_after": float(env.env.sim.data.time)}
                    prepared = None; feedback.append(entry); event("feedback", **entry)
                    observe(obs)
                    return obs, reward, done, info

            try:
                set_seed_everywhere(spec["pair_seed"])
                entry = task_inventory[spec["order"]]
                if sha256(entry["bddl"]) != entry["sha256"]:
                    raise ValueError("Pinned task BDDL changed")
                bddl = Path(spec["bddl"])
                assert sha256(bddl) == spec["bddl_sha256"] and sha256(spec["init_file"]) == spec["init_sha256"]
                task_index = spec["task_id"] if a.condition == "clean" else spec["plus_task_index"]
                task = suite.get_task(task_index)
                expected_name = spec["task_name"] if a.condition == "clean" else spec["name"]
                assert task.name == expected_name
                state = np.asarray(suite.get_task_init_states(task_index)[spec["initial_state_id"]]).copy()
                state_hash = hashlib.sha256(np.ascontiguousarray(state).tobytes()).hexdigest()
                if a.condition == "perturbed":
                    assert state_hash == state_hashes[spec["order"]]
                # Plus parses view, robot and noise parameters from the full task filename.
                env_bddl = bddl if a.condition == "clean" else bddl.parent / (spec["name"] + ".bddl")
                env = OffScreenRenderEnv(bddl_file_name=str(env_bddl), camera_heights=256, camera_widths=256)
                env.seed(0)
                event("initialization", task=expected_name, state_sha256=state_hash, seed=spec["pair_seed"],
                      instruction=spec["instruction"].lower(), bddl=str(env_bddl))
                with patch.object(evaluation, "get_action", side_effect=query), \
                     patch.object(evaluation, "process_action", side_effect=process), \
                     patch.object(evaluation, "log_message", side_effect=log):
                    success, _ = evaluation.run_episode(cfg, Proxy(), spec["instruction"].lower(), model,
                        evaluation.get_image_resize_size(cfg), processor=processor, action_head=head,
                        proprio_projector=proprio, initial_state=state)
                if error or not feedback or bool(success) != feedback[-1]["predicate"]:
                    raise RuntimeError(error or "Official success predicate mismatch")
                assert success or len(feedback) == 230
            except Exception as exc:
                error = traceback.format_exc(); event("exception", error=repr(exc), traceback=error)
            finally:
                if env is not None:
                    env.close()
            event("episode_end", success=bool(success) if error is None else None, error=error)

        category = spec.get("category", "clean").replace(" ", "_")
        outcome = "infra" if error else ("success" if success else "failure")
        video = None
        if frames and (error or not list((out / "videos").glob(f"{category}_{outcome}_*.mp4"))):
            vp = out / "videos" / f"{category}_{outcome}_{name}.mp4"
            assert not vp.exists()
            with imageio.get_writer(str(vp), fps=20, codec="libx264", macro_block_size=1,
                                    pixelformat="yuv420p", ffmpeg_log_level="warning") as writer:
                for frame in frames:
                    writer.append_data(frame)
            video = str(vp.relative_to(out))
        result = dict(spec, index=index, attempt=attempt, policy=a.policy, condition=a.condition,
            status="infrastructure_error" if error else "complete", success=bool(success) if not error else None,
            error=error, trace=str(trace_path.relative_to(out)), video=video, inference_latency_ms=queries,
            reward=feedback[-1]["reward"] if feedback else None, done=feedback[-1]["done"] if feedback else None,
            terminal_predicate=feedback[-1]["predicate"] if feedback else None, environment_step_seconds=env_step_seconds,
            inference_count=len(queries), executed_actions=len(feedback), episode_length=max(0,len(feedback)-10),
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(), wall_seconds=time.perf_counter()-start)
        save_exclusive(out / "episodes" / (name + ".json"), result)
        return result

    try:
        for index, spec in enumerate(specs):
            if (a.run / 'STOP_REQUESTED').exists(): raise RuntimeError('Requested safe stop between episodes')
            if completed(index) is not None:
                continue
            if foreign.is_set():
                raise RuntimeError("GPU contention; stop before next episode")
            attempt = len(list((out / "traces").glob(f"{index:03d}_try*.jsonl.gz"))) + 1
            active[0] = index
            print("START", a.policy, a.condition, index, attempt, flush=True)
            result = execute(index, spec, attempt)
            active[0] = None
            print("END", a.policy, a.condition, index, result["status"], result["episode_length"], flush=True)
            if result["status"] != "complete":
                raise RuntimeError("Infrastructure failure preserved; inspect before resuming")
    finally:
        stop.set(); thread.join(timeout=12)
    rows = [completed(i) for i in range(len(specs))]
    assert all(rows)
    save_exclusive(out / f"summary_attempt{a.launch:02d}.json", {"status": "complete", "episodes": len(rows),
        "policy": a.policy, "condition": a.condition})


if __name__ == "__main__":
    main()
