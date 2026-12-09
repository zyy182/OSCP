"""Task-ID records and fixed-task, seeded final evaluation for OSCP training and evaluation runs.

Fixed tasks and explicit generation seeds do not guarantee identical tokens across
backends, hardware, or execution layouts.
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import OrderedDict
from typing import Dict, List


def _finite(value, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return value


def _public_task_id(task_id: str) -> str:
    """Normalize filesystem-backed task IDs (e.g. ALFWorld game paths) to a
    machine-independent relative dataset identifier before writing JSONL records.
    """
    if not task_id:
        return ""
    norm = task_id.replace("\\", "/")
    for marker in ("/valid_unseen/", "/valid_seen/", "/train/", "/json_2.1.1/"):
        idx = norm.find(marker)
        if idx != -1:
            return norm[idx + 1:]
    if os.path.isabs(task_id) or (len(norm) >= 2 and norm[1] == ":"):
        parts = [p for p in norm.split("/") if p]
        return "/".join(parts[-3:]) if len(parts) >= 3 else (parts[-1] if parts else "")
    return task_id


def append_jsonl_batch(path: str, objs: List[Dict]) -> None:
    """Write a batch of JSONL records in a single open/write/close call."""
    if not objs:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = "".join(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n" for obj in objs)
    with open(path, "a") as f:
        f.write(payload)


def trajectory_rows(batch) -> List[Dict]:
    """One row per trajectory of a raw (un-adjusted) rollout batch."""
    ntb = batch.non_tensor_batch
    step_idx = ntb["step_idx"]
    by: "OrderedDict[str, List[int]]" = OrderedDict()
    for i, t in enumerate(ntb["traj_uid"]):
        by.setdefault(t, []).append(i)
    out = []
    for t, rows in by.items():
        last = max(rows, key=lambda r: int(step_idx[r]))
        score = ntb["step_task_score"][last] if "step_task_score" in ntb else None
        # The collector uses NaN for unavailable task scores (e.g. ALFWorld).
        score = None if score is None or math.isnan(float(score)) else _finite(score, "task_score")
        reward = _finite(ntb["episode_rewards"][rows[0]], "episode_reward")
        task = ntb["task_id"][rows[0]] if "task_id" in ntb else None
        row = {
            "traj_uid": str(t),
            "group_uid": str(ntb["uid"][rows[0]]),
            "task_id": str(task) if task is not None else "",
            "episode_reward": reward,
            "won": bool(ntb["step_won"][last]) if "step_won" in ntb else reward > 5.0,
            "task_score": score,
            "length": len(rows),
        }
        if "goal_sha256" in ntb:
            goal = ntb["goal_sha256"][rows[0]]
            if any(ntb["goal_sha256"][r] != goal for r in rows):
                raise ValueError(f"Inconsistent goal fingerprint within trajectory {t}")
            row["goal_sha256"] = str(goal) if goal is not None else None
        out.append(row)
    return out


def _summ(rows: List[Dict]) -> Dict:
    n = len(rows)
    if not n:
        raise ValueError("Cannot summarize an empty final evaluation")
    won = sum(1 for r in rows if r["won"])
    scores = [_finite(r["task_score"], "task_score") for r in rows if r["task_score"] is not None]
    rewards = [_finite(r["episode_reward"], "episode_reward") for r in rows]
    return {"n": n, "n_won": won, "success_rate": won / n,
            "mean_length": math.fsum(r["length"] for r in rows) / n,
            "episode_reward_mean": math.fsum(rewards) / n,
            "n_scored": len(scores),
            "task_score_mean_x100": 100.0 * math.fsum(scores) / len(scores) if scores else None}


def _goal_fingerprints(rows: List[Dict], expected_catalog=None) -> Dict[str, str]:
    """Validate hashes; content aliases require an independently frozen ID catalog.

    Repeated IDs are allowed here for padded workers only; final coverage checks
    still require every evaluated task ID to be unique.
    """
    if expected_catalog is not None:
        if not isinstance(expected_catalog, list) or not expected_catalog or any(
                not isinstance(h, str) or len(h) != 64 or any(c not in "0123456789abcdef" for c in h)
                for h in expected_catalog):
            raise ValueError("Invalid canonical goal catalogue")
    elif not any(r.get("goal_sha256") not in (None, "") for r in rows):
        return {}
    by_task, by_goal = {}, {}
    for r in rows:
        task, goal = r["task_id"], r.get("goal_sha256")
        if not isinstance(goal, str) or len(goal) != 64 or any(c not in "0123456789abcdef" for c in goal):
            raise ValueError(f"Missing or invalid goal_sha256 for task {task}")
        if task in by_task and by_task[task] != goal:
            raise ValueError(f"Different goal fingerprints for task {task}")
        if expected_catalog is not None:
            try:
                index = int(task)
            except (TypeError, ValueError):
                raise ValueError(f"Invalid canonical goal task ID: {task}") from None
            if str(index) != str(task) or not 0 <= index < len(expected_catalog) or expected_catalog[index] != goal:
                raise ValueError(f"WebShop executed goal content differs from canonical catalogue for task {task}")
        elif goal in by_goal and by_goal[goal] != task:
            raise ValueError(f"Duplicate goal fingerprint for tasks {by_goal[goal]} and {task}")
        by_task[task], by_goal[goal] = goal, task
    return by_task


def _validate_tasks(tasks, split: str) -> None:
    if not tasks or any(t is None or not str(t).strip() for t in tasks):
        raise ValueError(f"{split}: task coverage must be nonempty with nonempty IDs")
    if len(set(map(str, tasks))) != len(tasks):
        raise ValueError(f"{split}: duplicate task IDs")


def _close_alfworld_training_pools(trainer) -> None:
    """Drain obsolete CPU environment pools, never the GPU actor/rollout group.

    The final evaluator creates its own fixed-task pools. Keeping both 128-worker
    training/validation pools alive would raise its first-chunk high-water mark
    from 128 to 384 ALF actors. A failed drain must abort, not hide resource leaks.
    """
    if getattr(trainer, "_oscp_alf_pools_closed", False):
        return
    pools = []
    seen = set()
    for name in ("envs", "val_envs"):
        value = getattr(trainer, name, None)
        managers = value.values() if isinstance(value, dict) else (value,)
        for manager in managers:
            if manager is None:
                continue
            underlying = getattr(manager, "envs", manager)
            if id(underlying) in seen:
                continue
            seen.add(id(underlying))
            # The manager inherits close() from EnvironmentManagerBase; drain
            # the underlying pool directly so aliases have one exact owner.
            close = getattr(underlying, "close", None)
            if not callable(close):
                raise TypeError(f"ALFWorld {name} pool has no synchronous close()")
            pools.append(close)
    errors = []
    for close in pools:
        try:
            close()
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    if errors:
        raise RuntimeError("ALFWorld environment-pool drain failed: " + "; ".join(errors))
    trainer.envs = None
    trainer.val_envs = None
    trainer._oscp_alf_pools_closed = True


def final_full_eval(trainer, out_dir: str) -> Dict:
    """Evaluate the CURRENT actor once on every task of the configured final splits.

    ALFWorld: fresh workers per chunk, each bound to one fixed game file of the split.
    WebShop: the existing validation workers with forced goal indices; the last chunk is
    padded with repeated goals that are discarded from the statistics.
    Sampling uses validation kwargs and a recorded seed per split/chunk. This does
    not promise token-level determinism across backends, hardware, or layouts.
    """
    from verl import DataProto
    cfg = trainer.config
    fe = cfg.oscp_records
    env_name = cfg.env.env_name.lower()
    chunk = int(cfg.data.val_batch_size)
    max_tasks = int(fe.get("final_eval_max_tasks", 0) or 0)   # smoke only; 0 = every task
    base_seed = int(fe.get("final_eval_seed", 12345))
    splits = list(fe.final_eval_splits)
    _validate_tasks(splits, "final_eval_splits")
    if chunk < 1 or max_tasks < 0:
        raise ValueError("Final eval requires positive val_batch_size and nonnegative max_tasks")
    template = None
    for test_data in trainer.val_dataloader:
        template = DataProto.from_single_dict(test_data)
        break
    if template is None or len(template) < 1:
        raise ValueError("Final eval requires a nonempty validation template")

    def gen_batch_for(n, seed):
        if not 0 < n <= len(template):
            raise ValueError(f"Final eval batch {n} exceeds validation template size {len(template)}")
        b = template.select_idxs(list(range(n)))
        keys = ["input_ids", "attention_mask", "position_ids"]
        nkeys = [k for k in ("raw_prompt_ids", "data_source", "raw_prompt", "tools_kwargs", "env_kwargs")
                 if k in b.non_tensor_batch]
        g = b.pop(batch_keys=keys, non_tensor_batch_keys=nkeys)
        g.meta_info = {
            "eos_token_id": trainer.tokenizer.eos_token_id,
            "pad_token_id": trainer.tokenizer.pad_token_id,
            "recompute_log_prob": False,
            "do_sample": cfg.actor_rollout_ref.rollout.val_kwargs.do_sample,
            "validate": True,
            "seed": seed,
        }
        return g

    if "alfworld" in env_name:
        # Final evaluation is after the final checkpoint: training/periodic-val
        # environments are obsolete and must be drained BEFORE any new ALF actor.
        _close_alfworld_training_pools(trainer)

    results = {}
    seen_tasks, seen_goals = set(), set()
    os.makedirs(out_dir, exist_ok=True)
    for split_index, split in enumerate(splits):
        t0 = time.time()
        rows_all: List[Dict] = []
        generation_seeds = []
        catalog = None
        if "alfworld" in env_name:
            from agent_system.environments.env_manager import AlfWorldEnvironmentManager
            from agent_system.environments.env_package.alfworld import alfworld_projection, build_alfworld_envs
            from functools import partial
            import agent_system.environments.env_manager as em
            alf_cfg = os.path.join(os.path.dirname(em.__file__), "env_package/alfworld/configs/config_tw.yaml")
            from omegaconf import OmegaConf
            res = OmegaConf.to_container(cfg.env.resources_per_worker, resolve=True)
            probe = build_alfworld_envs(alf_cfg, seed=cfg.env.seed + 2000, env_num=1, group_n=1,
                                        resources_per_worker=res, is_train=False,
                                        env_kwargs={"eval_dataset": split})
            games = list(probe.split_game_files)
            probe.close()
            tasks = games[:max_tasks] if max_tasks else games
            _validate_tasks(tasks, split)
            for chunk_index, s in enumerate(range(0, len(tasks), chunk)):
                part = tasks[s:s + chunk]
                seed = base_seed + split_index + chunk_index
                generation_seeds.append(seed)
                envs_ = build_alfworld_envs(alf_cfg, seed=cfg.env.seed + 2000, env_num=len(part), group_n=1,
                                            resources_per_worker=res, is_train=False,
                                            env_kwargs={"eval_dataset": split, "fixed_game_files": part})
                mgr = AlfWorldEnvironmentManager(envs_, partial(alfworld_projection), cfg)
                try:
                    out = trainer.traj_collector.multi_turn_loop(gen_batch=gen_batch_for(len(part), seed),
                                                                 actor_rollout_wg=trainer.actor_rollout_wg,
                                                                 envs=mgr, is_train=False)
                finally:
                    envs_.close()
                rows = trajectory_rows(out)
                got = sorted(r["task_id"] for r in rows)
                if got != sorted(part):
                    raise ValueError("ALFWorld final eval: executed games differ from the requested chunk")
                rows_all.extend(rows)
        elif "webshop" in env_name:
            if split != "test_goals_0_499":
                raise ValueError(f"Unsupported WebShop final split: {split}")
            mgr = trainer.val_envs
            if isinstance(mgr, dict):
                raise ValueError("WebShop final eval requires one validation manager")
            catalog = getattr(mgr.envs, "goal_hashes", None)
            n_workers = mgr.envs.num_processes
            if n_workers < 1:
                raise ValueError("WebShop final eval requires positive worker count")
            tasks = list(range(500))[:max_tasks] if max_tasks else list(range(500))
            _validate_tasks(tasks, split)
            for chunk_index, s in enumerate(range(0, len(tasks), n_workers)):
                part = tasks[s:s + n_workers]
                seed = base_seed + split_index + chunk_index
                generation_seeds.append(seed)
                n_real = len(part)
                padded = part + [part[i % n_real] for i in range(n_workers - n_real)]
                mgr.envs.set_forced_goals(padded)
                try:
                    out = trainer.traj_collector.multi_turn_loop(gen_batch=gen_batch_for(n_workers, seed),
                                                                 actor_rollout_wg=trainer.actor_rollout_wg,
                                                                 envs=mgr, is_train=False)
                finally:
                    mgr.envs.set_forced_goals(None)
                rows = trajectory_rows(out)
                if [r["task_id"] for r in rows] != [str(t) for t in padded]:
                    raise ValueError("WebShop final eval: goal order mismatch")
                _goal_fingerprints(rows, expected_catalog=catalog)  # validate discarded padding too
                rows_all.extend(rows[:n_real])
        else:
            raise ValueError(env_name)
        ids = [r["task_id"] for r in rows_all]
        _validate_tasks(ids, split)
        if sorted(ids) != sorted(map(str, tasks)):
            raise ValueError(f"{split}: final task coverage differs from requested tasks")
        goals = _goal_fingerprints(rows_all, expected_catalog=catalog)
        if seen_tasks.intersection(ids) or seen_goals.intersection(goals.values()):
            raise ValueError(f"{split}: final evaluation splits overlap")
        seen_tasks.update(ids)
        seen_goals.update(goals.values())
        with open(os.path.join(out_dir, f"final_eval_{split}.jsonl"), "w") as f:
            for r in rows_all:
                pub = dict(r)
                pub["task_id"] = _public_task_id(pub.get("task_id", ""))
                f.write(json.dumps(pub, sort_keys=True, allow_nan=False) + "\n")
        summ = _summ(rows_all)
        if goals:
            summ["n_unique_goal_contents"] = len(set(goals.values()))
            summ["n_duplicate_goal_entries"] = len(goals) - summ["n_unique_goal_contents"]
        summ["seconds"] = time.time() - t0
        summ["generation_seeds"] = generation_seeds
        results[split] = summ
        print(f"[oscp final eval] {split}: {summ}", flush=True)
    with open(os.path.join(out_dir, "final_eval_summary.json"), "w") as f:
        json.dump({"global_step": int(trainer.global_steps), "splits": results,
                   "final_eval_seed": base_seed,
                   "generation_seed_formula": "final_eval_seed + split_index + chunk_index (zero-based)",
                   "token_determinism_guaranteed": False,
                   "val_kwargs": {"temperature": _finite(cfg.actor_rollout_ref.rollout.val_kwargs.temperature, "temperature"),
                                  "do_sample": bool(cfg.actor_rollout_ref.rollout.val_kwargs.do_sample)}},
                  f, indent=1, sort_keys=True, allow_nan=False)
    return results
