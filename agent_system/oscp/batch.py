"""Build the OSCP auxiliary SFT batch from one on-policy training rollout.

Called on the driver with the raw rollout (``gen_batch_output``, before
``adjust_batch`` duplicates rows), so every ``(traj_uid, step_idx)`` appears once.

Each OSCP sample consists of the initial policy prompt plus the cumulative
post-action interaction history through step ``j`` (excluding the final step),
followed by the ground-truth ordered state-change target and ``<|im_end|>``.
Loss is computed only on the target tokens (including ``<|im_end|>``).
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
import math
from typing import Dict, List

import numpy as np
import torch

from agent_system.oscp.targets import (
    build_cumulative_prefix,
    build_targets,
    group_norm_weights,
    normalize_env,
    parse_target_types,
    trajectory_reward_eligible,
)


def _engine_bool(value):
    """Accept boolean array scalars; never coerce unknowns/strings/integers to False."""
    return bool(value) if isinstance(value, (bool, np.bool_)) else None


def collect_trajectories(batch, tokenizer) -> "OrderedDict[str, Dict]":
    """Group raw rollout rows in chronological order with outcome and state metadata.

    ``result_obs`` stores the post-action environment observation (including terminal
    feedback). Missing observations remain ``None`` and are rejected during prefix
    construction rather than substituted with reset text.
    """
    ntb = batch.non_tensor_batch
    traj = ntb["traj_uid"]
    step_idx = np.asarray(ntb["step_idx"]).astype(np.int64)
    responses = batch.batch["responses"]
    resp_mask = batch.batch["attention_mask"][:, -responses.size(1):]
    full_texts = []
    for i in range(responses.size(0)):
        ids = responses[i][resp_mask[i].bool()].tolist()
        plain = tokenizer.decode(ids, skip_special_tokens=True)
        full_texts.append(tokenizer.decode(ids, skip_special_tokens=False) if plain.strip() else None)
    by = defaultdict(list)
    for i in range(len(traj)):
        by[traj[i]].append(i)
    out: "OrderedDict[str, Dict]" = OrderedDict()
    for t, rows in by.items():
        rows = sorted(rows, key=lambda r: int(step_idx[r]))
        if len({int(step_idx[r]) for r in rows}) != len(rows):
            raise ValueError(f"OSCP: duplicated step rows in trajectory {t}")
        steps = []
        for r in rows:
            steps.append({
                "response_text": full_texts[r],
                "task_id": str(ntb["task_id"][r]) if "task_id" in ntb else None,
                "oscp_state_before": ntb["oscp_state_before"][r] if "oscp_state_before" in ntb else None,
                "oscp_state_after": ntb["oscp_state_after"][r] if "oscp_state_after" in ntb else None,
                "outcome_done": _engine_bool(ntb["outcome_done"][r]) if "outcome_done" in ntb else None,
                "outcome_truncated": (_engine_bool(ntb["outcome_truncated"][r])
                                      if "outcome_truncated" in ntb else None),
                "step_won": _engine_bool(ntb["step_won"][r]) if "step_won" in ntb else None,
                "result_obs": ntb["result_obs"][r] if "result_obs" in ntb else None,
            })
        try:
            reward = float(ntb["episode_rewards"][rows[0]])
        except (TypeError, ValueError, OverflowError):
            reward = float("nan")
        out[t] = {
            "group": ntb["uid"][rows[0]],
            "reward": reward,
            "complete_history": [int(step_idx[r]) for r in rows] == list(range(len(rows))),
            "rows": rows,
            "steps": steps,
        }
    return out


def build_oscp_batch(batch, tokenizer, cfg: Dict, world_size: int, rng: np.random.RandomState):
    """Build an OSCP auxiliary batch and return ``(DataProto or None, metrics, previews)``.

    Enforces the success filter ``reward > success_threshold`` (with ``success_threshold >= 5``).
    """
    thr = float(cfg.get("success_threshold", 5.0))
    if not math.isfinite(thr) or thr < 5.0:
        raise ValueError("OSCP: success_threshold must be finite and >= 5 (strict success gate)")
    from verl import DataProto

    env = normalize_env(cfg["env_name"])
    types = parse_target_types(cfg["targets"])
    horizon = cfg.get("horizon")
    if horizon is not None:
        if type(horizon) is not int or horizon <= 0:
            raise ValueError(f"OSCP: horizon must be None or a positive int, got {horizon!r}")
        if types != ["oscp_trace"]:
            raise ValueError(f"OSCP: horizon requires single target ['oscp_trace'], got {types!r}")
    if "full_state_trace" in types:
        if types != ["full_state_trace"]:
            raise ValueError("full_state_trace is a single-target ablation; do not mix with other targets")
        return _build_full_state_oscp_batch(batch, tokenizer, cfg, world_size, rng, env, thr)

    max_per_traj = int(cfg.get("max_samples_per_traj", 0) or 0)
    max_total = int(cfg.get("max_samples_per_update", 0) or 0)
    max_prefix = int(cfg["max_prefix_len"])
    max_target = int(cfg["max_target_len"])
    group_norm = bool(cfg.get("group_norm", True))

    trajs = collect_trajectories(batch, tokenizer)
    prompts = batch.batch["prompts"]
    prompt_len = prompts.size(1)
    prompt_mask = batch.batch["attention_mask"][:, :prompt_len]
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")

    samples: List[Dict] = []
    traj_records = []
    n_succ = 0
    dropped_len = 0
    per_type = defaultdict(int)
    # raw_eligible/dropped_unknown count trajectories; class and toolong count samples.
    eligibility_targets = ("oscp_net", "oscp_trace")
    state_counts = {
        tt: dict.fromkeys((
            "raw_eligible", "dropped_unknown", "drop_toolong",
            "built_empty", "built_nonempty", "used_empty", "used_nonempty",
        ), 0)
        for tt in types
    }
    for t, tr in trajs.items():
        if trajectory_reward_eligible(tr["reward"], thr):
            n_succ += 1
        traj_samples = []
        # Keep prefix eligibility identical across oscp_trace, oscp_net, and finite-horizon
        # ablations: a step is eligible only if both full-horizon trace and net targets fit
        # within max_prefix_len / max_target_len.
        state_cache, state_pair_reject = {}, {}
        if trajectory_reward_eligible(tr["reward"], thr) and tr["complete_history"]:
            for kind in eligibility_targets:
                state_cache[kind] = build_targets(tr["steps"], kind, env, horizon=None)
            first = tr["rows"][0]
            first_text = tokenizer.decode(prompts[first][prompt_mask[first].bool()].tolist(), skip_special_tokens=False)
            for kind, candidates in state_cache.items():
                for candidate in candidates:
                    prefix = build_cumulative_prefix(first_text, tr["steps"], candidate["step"], candidate["instruction"])
                    if prefix is None:
                        state_pair_reject[candidate["step"]] = "unknown"
                    elif (len(tokenizer.encode(prefix, add_special_tokens=False)) > max_prefix or
                          len(tokenizer.encode(candidate["target"], add_special_tokens=False)) + 1 > max_target):
                        state_pair_reject.setdefault(candidate["step"], "length")
            if horizon is not None and state_cache.get("oscp_trace"):
                windowed = build_targets(tr["steps"], "oscp_trace", env, horizon=horizon)
                if [x["step"] for x in windowed] != [x["step"] for x in state_cache["oscp_trace"]]:
                    raise RuntimeError("OSCP horizon target steps diverged from full-horizon steps")
                state_cache["oscp_trace"] = windowed
        for tt in types:
            if not trajectory_reward_eligible(tr["reward"], thr):
                continue
            counters = state_counts[tt]
            counters["raw_eligible"] += 1
            if not tr["complete_history"]:
                counters["dropped_unknown"] += 1
                continue
            tgts = state_cache.get(tt, [])
            if not tgts:
                counters["dropped_unknown"] += 1
            if max_per_traj and len(tgts) > max_per_traj:
                tgts = tgts[-max_per_traj:]
            unknown_prefix = False
            for g in tgts:
                if g["step"] in state_pair_reject:
                    if state_pair_reject[g["step"]] == "unknown":
                        unknown_prefix = True
                    else:
                        dropped_len += 1
                        counters["drop_toolong"] += 1
                    continue
                r = tr["rows"][0]
                p_ids = prompts[r][prompt_mask[r].bool()].tolist()
                p_text = tokenizer.decode(p_ids, skip_special_tokens=False)
                prefix = build_cumulative_prefix(p_text, tr["steps"], g["step"], g["instruction"])
                if prefix is None:
                    unknown_prefix = True
                    continue
                new_ids = tokenizer.encode(prefix, add_special_tokens=False)
                tgt_ids = tokenizer.encode(g["target"], add_special_tokens=False) + [im_end]
                if len(new_ids) > max_prefix or len(tgt_ids) > max_target:
                    if horizon is not None:
                        raise ValueError(
                            f"OSCP finite-horizon target (H={horizon}) overflowed max_prefix/max_target "
                            f"for full-horizon eligible step {g['step']}"
                        )
                    dropped_len += 1
                    counters["drop_toolong"] += 1
                    continue
                sample = {
                    "prefix": new_ids,
                    "target": tgt_ids,
                    "type": tt,
                    "n_items": g["n_items"],
                    "target_text": g["target"],
                    "instruction": g["instruction"],
                    "step": g["step"],
                    "traj_uid": t,
                }
                for key in (
                    "state_success", "state_empty", "state_projection", "state_provenance",
                    "prefix_kind", "final_step", "input_last_step",
                ):
                    sample[key] = g[key]
                state_counts[tt]["built_empty" if g["state_empty"] else "built_nonempty"] += 1
                traj_samples.append(sample)
                per_type[tt] += 1
            if unknown_prefix:
                counters["dropped_unknown"] += 1
        traj_records.append((tr["group"], len(traj_samples)))
        samples.extend(traj_samples)

    metrics = {
        "oscp/n_traj": float(len(trajs)),
        "oscp/n_traj_success": float(n_succ),
        "oscp/n_samples_built": float(len(samples)),
        "oscp/n_dropped_too_long": float(dropped_len),
    }
    for tt in types:
        metrics[f"oscp/n_samples_{tt}"] = float(per_type[tt])
    for tt, counts in state_counts.items():
        metrics.update({f"oscp/{tt}_{key}": float(value) for key, value in counts.items()})
    if not samples:
        metrics["oscp/n_samples_used"] = 0.0
        return None, metrics, []

    weights = group_norm_weights(traj_records) if group_norm else [1.0] * len(samples)
    assert len(weights) == len(samples)
    for s, w in zip(samples, weights):
        s["weight"] = float(w)
    metrics["oscp/weight_min"] = float(min(weights))
    metrics["oscp/weight_max"] = float(max(weights))

    order = rng.permutation(len(samples))
    if max_total and len(order) > max_total:
        order = order[:max_total]
    chosen = [samples[i] for i in order]
    for tt in types:
        metrics[f"oscp/{tt}_used_samples"] = float(sum(s["type"] == tt for s in chosen))
    for tt in state_counts:
        own = [s for s in chosen if s["type"] == tt]
        for empty, label in ((True, "empty"), (False, "nonempty")):
            metrics[f"oscp/{tt}_used_{label}"] = float(sum(s["state_empty"] is empty for s in own))
        metrics[f"oscp/{tt}_unique_targets_used"] = float(len({s["target_text"] for s in own}))
    metrics["oscp/n_samples_used"] = float(len(chosen))
    metrics["oscp/target_tokens_mean"] = float(np.mean([len(s["target"]) for s in chosen]))
    metrics["oscp/prefix_tokens_mean"] = float(np.mean([len(s["prefix"]) for s in chosen]))

    n_real = len(chosen)
    n_pad = (-n_real) % world_size
    PL = max(len(s["prefix"]) for s in chosen)
    RL = max(len(s["target"]) for s in chosen)
    N = n_real + n_pad
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids = torch.full((N, PL + RL), pad_id, dtype=torch.long)
    attn = torch.zeros((N, PL + RL), dtype=torch.long)
    loss_mask = torch.zeros((N, RL), dtype=torch.float32)
    weight = torch.zeros((N,), dtype=torch.float32)
    for i, s in enumerate(chosen):
        p, g = s["prefix"], s["target"]
        input_ids[i, PL - len(p):PL] = torch.tensor(p)
        input_ids[i, PL:PL + len(g)] = torch.tensor(g)
        attn[i, PL - len(p):PL + len(g)] = 1
        loss_mask[i, :len(g)] = 1.0
        weight[i] = s["weight"]
    for i in range(n_real, N):     # padding rows: one valid token, zero loss / weight
        input_ids[i, PL] = im_end
        attn[i, PL] = 1
    position_ids = torch.clamp(torch.cumsum(attn, dim=1) - 1, min=0)
    data = DataProto.from_dict(tensors={
        "input_ids": input_ids, "attention_mask": attn, "position_ids": position_ids,
        "responses": input_ids[:, PL:].clone(), "aux_loss_mask": loss_mask, "aux_weight": weight,
    })
    metrics["oscp/n_pad_rows"] = float(n_pad)
    preview_keys = (
        "type", "traj_uid", "step", "instruction", "target_text", "weight",
        "prefix_kind", "final_step", "input_last_step",
        "state_success", "state_empty", "state_projection", "state_provenance",
    )
    preview = [{k: s[k] for k in preview_keys} for s in chosen[:4]]
    return data, metrics, preview


def _build_full_state_oscp_batch(batch, tokenizer, cfg, world_size, rng, env, thr):
    """Build the FullStates ablation batch using shared trace/net base eligibility
    followed by full-target length filtering.
    """
    from verl import DataProto
    tt = "full_state_trace"
    max_prefix, max_target = int(cfg["max_prefix_len"]), int(cfg["max_target_len"])
    max_per_traj = int(cfg.get("max_samples_per_traj", 0) or 0)
    max_total = int(cfg.get("max_samples_per_update", 0) or 0)
    raw_indices = batch.non_tensor_batch["step_idx"]
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) for i in raw_indices):
        raise ValueError("full_state_trace requires native integral step indices")
    trajs = collect_trajectories(batch, tokenizer)
    prompts = batch.batch["prompts"]
    prompt_mask = batch.batch["attention_mask"][:, :prompts.size(1)]
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    counts = dict.fromkeys((
        "raw_eligible", "dropped_unknown", "no_future", "candidates_total", "candidates",
        "drop_per_traj_cap", "base_eligible", "drop_base_unknown", "drop_base_length",
        "drop_prefix_overflow", "drop_target_overflow", "admitted", "used",
    ), 0)
    stages = ("candidate", "base_eligible", "admitted", "used")
    coverage = {stage: set() for stage in stages}
    for stage in stages:
        for key in (
            "fulltarget_tokens", "future_state_occurrences", "empty_fact_state_occurrences",
            "unchanged_state_occurrences", "prefix_max_tokens", "target_max_tokens",
        ):
            counts[stage + "_" + key] = 0

    def observe(stage, sample):
        counts[stage + "_fulltarget_tokens"] += len(sample["target"])
        counts[stage + "_future_state_occurrences"] += sample["n_items"]
        counts[stage + "_empty_fact_state_occurrences"] += sample["future_empty_fact_states"]
        counts[stage + "_unchanged_state_occurrences"] += sample["future_unchanged_states"]
        counts[stage + "_prefix_max_tokens"] = max(counts[stage + "_prefix_max_tokens"], len(sample["prefix"]))
        counts[stage + "_target_max_tokens"] = max(counts[stage + "_target_max_tokens"], len(sample["target"]))
        coverage[stage].update((sample["traj_uid"], idx) for idx in sample["future_state_indices"])

    samples, traj_records = [], []
    n_succ, dropped_len = 0, 0
    for traj_uid, tr in trajs.items():
        if not trajectory_reward_eligible(tr["reward"], thr):
            continue
        n_succ += 1
        counts["raw_eligible"] += 1
        if not tr["complete_history"]:
            counts["dropped_unknown"] += 1
            continue
        if len(tr["steps"]) < 2:
            counts["no_future"] += 1
            continue
        tgts = build_targets(tr["steps"], tt, env)
        if not tgts:
            counts["dropped_unknown"] += 1
            continue
        first = tr["rows"][0]
        first_text = tokenizer.decode(prompts[first][prompt_mask[first].bool()].tolist(), skip_special_tokens=False)
        # Apply the same trace/net base prefix-eligibility check before full-state target sizing.
        pair_reject = {}
        for kind in ("oscp_net", "oscp_trace"):
            for candidate in build_targets(tr["steps"], kind, env):
                prefix = build_cumulative_prefix(first_text, tr["steps"], candidate["step"], candidate["instruction"])
                if prefix is None:
                    pair_reject[candidate["step"]] = "unknown"
                elif (len(tokenizer.encode(prefix, add_special_tokens=False)) > max_prefix or
                      len(tokenizer.encode(candidate["target"], add_special_tokens=False)) + 1 > max_target):
                    pair_reject.setdefault(candidate["step"], "length")
        counts["candidates_total"] += len(tgts)
        if max_per_traj and len(tgts) > max_per_traj:
            counts["drop_per_traj_cap"] += len(tgts) - max_per_traj
            tgts = tgts[-max_per_traj:]
        own, unknown_prefix = [], False
        for g in tgts:
            counts["candidates"] += 1
            prefix = build_cumulative_prefix(first_text, tr["steps"], g["step"], g["instruction"])
            prefix_ids = [] if prefix is None else tokenizer.encode(prefix, add_special_tokens=False)
            target_ids = tokenizer.encode(g["target"], add_special_tokens=False) + [eos]
            sample = dict(g)
            sample.update(prefix=prefix_ids, target=target_ids, target_text=g["target"], traj_uid=traj_uid)
            observe("candidate", sample)
            reason = pair_reject.get(g["step"])
            if reason == "unknown":
                counts["drop_base_unknown"] += 1
                unknown_prefix = True
                continue
            if reason == "length":
                counts["drop_base_length"] += 1
                dropped_len += 1
                continue
            counts["base_eligible"] += 1
            observe("base_eligible", sample)
            if prefix is None:
                unknown_prefix = True
                continue
            prefix_over, target_over = len(prefix_ids) > max_prefix, len(target_ids) > max_target
            counts["drop_prefix_overflow"] += int(prefix_over)
            counts["drop_target_overflow"] += int(target_over)
            if prefix_over or target_over:
                dropped_len += 1
                continue
            counts["admitted"] += 1
            observe("admitted", sample)
            own.append(sample)
        if unknown_prefix:
            counts["dropped_unknown"] += 1
        traj_records.append((tr["group"], len(own)))
        samples.extend(own)

    metrics = {
        "oscp/n_traj": float(len(trajs)),
        "oscp/n_traj_success": float(n_succ),
        "oscp/n_samples_built": float(len(samples)),
        "oscp/n_dropped_too_long": float(dropped_len),
        "oscp/n_samples_full_state_trace": float(len(samples)),
    }

    def publish():
        metrics.update({"oscp/" + tt + "_" + k: float(v) for k, v in counts.items()})
        metrics.update({"oscp/" + tt + "_" + stage + "_unique_future_states": float(len(coverage[stage]))
                        for stage in stages})
        metrics.setdefault("oscp/" + tt + "_unique_targets_used", 0.0)
        for key in ("oscp/target_tokens_mean", "oscp/prefix_tokens_mean", "oscp/weight_min", "oscp/weight_max", "oscp/n_pad_rows"):
            metrics.setdefault(key, 0.0)
        metrics["oscp/" + tt + "_drop_toolong"] = float(dropped_len)
        metrics.update({
            "oscp/" + tt + "_built_empty": 0.0,
            "oscp/" + tt + "_used_empty": 0.0,
            "oscp/" + tt + "_built_nonempty": float(counts["admitted"]),
            "oscp/" + tt + "_used_nonempty": float(counts["used"]),
            "oscp/" + tt + "_used_samples": float(counts["used"]),
        })

    if not samples:
        metrics["oscp/n_samples_used"] = 0.0
        publish()
        return None, metrics, []
    weights = group_norm_weights(traj_records) if bool(cfg.get("group_norm", True)) else [1.0] * len(samples)
    assert len(weights) == len(samples)
    for sample, weight in zip(samples, weights):
        sample["weight"] = float(weight)
    metrics["oscp/weight_min"], metrics["oscp/weight_max"] = float(min(weights)), float(max(weights))
    order = rng.permutation(len(samples))
    if max_total and len(order) > max_total:
        order = order[:max_total]
    chosen = [samples[i] for i in order]
    counts["used"] = len(chosen)
    for sample in chosen:
        observe("used", sample)
    publish()
    metrics.update({
        "oscp/n_samples_used": float(len(chosen)),
        "oscp/" + tt + "_unique_targets_used": float(len({s["target_text"] for s in chosen})),
        "oscp/target_tokens_mean": float(np.mean([len(s["target"]) for s in chosen])),
        "oscp/prefix_tokens_mean": float(np.mean([len(s["prefix"]) for s in chosen])),
    })
    n_real = len(chosen)
    n_pad = (-n_real) % world_size
    PL, RL = max(len(s["prefix"]) for s in chosen), max(len(s["target"]) for s in chosen)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids = torch.full((n_real + n_pad, PL + RL), pad_id, dtype=torch.long)
    attn = torch.zeros_like(input_ids)
    loss_mask = torch.zeros((n_real + n_pad, RL), dtype=torch.float32)
    weight = torch.zeros((n_real + n_pad,), dtype=torch.float32)
    for i, sample in enumerate(chosen):
        p, g = sample["prefix"], sample["target"]
        input_ids[i, PL - len(p):PL] = torch.tensor(p)
        input_ids[i, PL:PL + len(g)] = torch.tensor(g)
        attn[i, PL - len(p):PL + len(g)] = 1
        loss_mask[i, :len(g)] = 1.0
        weight[i] = sample["weight"]
    for i in range(n_real, n_real + n_pad):
        input_ids[i, PL] = eos
        attn[i, PL] = 1
    position_ids = torch.clamp(torch.cumsum(attn, dim=1) - 1, min=0)
    data = DataProto.from_dict(tensors={
        "input_ids": input_ids, "attention_mask": attn,
        "position_ids": position_ids, "responses": input_ids[:, PL:].clone(),
        "aux_loss_mask": loss_mask, "aux_weight": weight,
    })
    metrics["oscp/n_pad_rows"] = float(n_pad)
    preview_keys = (
        "type", "traj_uid", "step", "instruction", "target_text", "weight", "n_items",
        "prefix_kind", "final_step", "input_last_step", "state_success", "state_empty",
        "state_projection", "state_provenance", "future_state_indices", "future_empty_fact_states",
        "future_unchanged_states", "future_unique_fact_sets",
    )
    preview = [{k: s[k] for k in preview_keys} for s in chosen[:4]]
    return data, metrics, preview
