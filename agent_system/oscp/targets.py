"""Ordered State-Change Prediction (OSCP) targets for step-wise RL rollouts."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

OSCP_TARGET_TYPES = (
    "oscp_trace",
    "oscp_net",
    "full_state_trace",
)

ASSISTANT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


def parse_target_types(spec) -> List[str]:
    """Parse a comma-separated string or sequence of OSCP target names."""
    if spec is None:
        return []
    raw = [s.strip() for s in spec.split(",")] if isinstance(spec, str) else [str(s).strip() for s in spec]
    out: List[str] = []
    for t in raw:
        if not t:
            continue
        if t not in OSCP_TARGET_TYPES:
            raise ValueError(f"Unknown OSCP target type {t!r}; expected one of {OSCP_TARGET_TYPES}")
        if t not in out:
            out.append(t)
    return out


def normalize_env(env_name: str) -> str:
    n = (env_name or "").lower()
    if "alfworld" in n:
        return "alfworld"
    if "webshop" in n:
        return "webshop"
    raise ValueError(f"Unsupported env_name for OSCP: {env_name!r}")


def validate_oscp_target_environment(env_name, targets, record_oscp_state=None) -> None:
    """Validate that the environment and state-capture flags match the chosen OSCP targets."""
    target_types = set(parse_target_types(targets))
    if not target_types:
        raise ValueError("OSCP training requires at least one valid target type")
    env = normalize_env(env_name)
    if env == "webshop" and target_types != {"oscp_trace"}:
        raise ValueError("WebShop OSCP training supports oscp_trace only")
    if record_oscp_state is not True:
        raise ValueError("OSCP training requires env.record_oscp_state=True for explicit state capture")


def trajectory_reward_eligible(reward, success_threshold=5.0) -> bool:
    """Return True when a trajectory's terminal reward qualifies for OSCP supervision."""
    try:
        reward = float(reward)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(reward) and reward > success_threshold


def build_cumulative_prefix(first_prompt, steps, input_last_step, instruction):
    """Build the cumulative post-action interaction prefix up to ``input_last_step``.

    The initial prompt supplies the task specification, followed by the full
    policy responses and observed environment feedback through step
    ``input_last_step``, and finally the OSCP prediction instruction.
    """
    if (not isinstance(first_prompt, str) or not first_prompt.endswith(ASSISTANT_SUFFIX)
            or type(input_last_step) is not int or not 0 <= input_last_step < len(steps) - 1):
        return None
    parts = [first_prompt[:-len(ASSISTANT_SUFFIX)],
             "\n\nObserved interaction data (full policy responses and environment feedback):"]
    for j in range(input_last_step + 1):
        step = steps[j]
        response, obs = step.get("response_text"), step.get("result_obs")
        if (not isinstance(response, str) or not response.strip()
                or not isinstance(obs, str) or not obs.strip()):
            return None
        # Escape control-token openers so quoted interaction text cannot inject chat turns.
        response_data = response.replace("<|", "\\u003c|")
        obs_data = obs.replace("<|", "\\u003c|")
        parts.append(f"\n\nInteraction step {j}\nPolicy response (thinking and action):\n{response_data}"
                     f"\nEnvironment result observation:\n{obs_data}")
    parts.append("\n\n" + instruction + ASSISTANT_SUFFIX)
    return "".join(parts)


def build_targets(
    steps: Sequence[Dict],
    target_type,
    env: str,
    horizon: int | None = None,
) -> List[Dict]:
    """Build OSCP prediction targets for one trajectory."""
    env_norm = normalize_env(env)
    types = [target_type] if isinstance(target_type, str) else list(target_type)
    if horizon is not None and types != ["oscp_trace"]:
        raise ValueError(f"OSCP horizon is only supported for single target ['oscp_trace'], got {types!r}")
    out: List[Dict] = []
    for tt in types:
        if tt in ("oscp_trace", "oscp_net"):
            from agent_system.oscp.state_changes import build_state_change_targets
            out.extend(build_state_change_targets(steps, env_norm, tt, horizon=horizon))
        elif tt == "full_state_trace":
            from agent_system.oscp.full_states import build_full_state_targets
            out.extend(build_full_state_targets(steps, env_norm))
        else:
            raise ValueError(f"Unknown OSCP target type: {tt!r}")
    return out


def group_norm_weights(traj_records):
    """OSCP inverse-group-success weighting: each sample has weight 1/m_g, where
    m_g is the number of contributing successful trajectories in its rollout group,
    renormalized to mean 1 over samples.

    traj_records: list of (group_id, n_samples). Returns per-sample weights, in order.
    """
    from collections import Counter
    m_g = Counter(g for g, c in traj_records if c > 0)
    w = []
    for g, c in traj_records:
        w.extend([1.0 / max(1, m_g[g])] * c)
    if w:
        mean = sum(w) / len(w)
        w = [x / mean for x in w]
    return w
