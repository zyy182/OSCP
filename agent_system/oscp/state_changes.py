"""Ordered state-change targets (OSCP) derived from grounded environment snapshots."""
from __future__ import annotations

import json

STATE_SCHEMA = "oscp-state-v1"
TARGETS = ("oscp_trace", "oscp_net")
SOURCES = {
    "alfworld": ("goal_entity_facts_v1", "textworld.facts.v1"),
    "webshop": ("shopping_configuration_v1", "webshop.session.v1"),
}
INSTRUCTIONS = {
    "oscp_trace": (
        "Predict the ordered realized state changes after the observed history through the "
        "successful end of this trajectory. Return a JSON list of transitions, each with added "
        "and removed facts. Omit transitions with no change. These are observed changes, not "
        "necessarily required or optimal changes."
    ),
    "oscp_net": (
        "Predict the net realized state difference between the end of the observed history and "
        "the successful end of this trajectory. Return JSON with added and removed facts. Omit "
        "changes that are later undone. This is an endpoint difference, not a minimal plan or a "
        "set of necessary goal conditions."
    ),
}


def parse_snapshot(value, env):
    """Validate and parse a grounded state snapshot dict; return None if invalid."""
    if not isinstance(value, dict) or env not in SOURCES:
        return None
    projection, provenance = SOURCES[env]
    if (value.get("schema") != STATE_SCHEMA or value.get("valid") is not True
            or value.get("env") != env or value.get("projection") != projection
            or value.get("provenance") != provenance
            or not isinstance(value.get("task_id"), str) or not value["task_id"]):
        return None
    raw = value.get("facts")
    if not isinstance(raw, list):
        return None
    facts = []
    for fact in raw:
        if (not isinstance(fact, (list, tuple)) or not 2 <= len(fact) <= 8
                or any(not isinstance(x, str) or not x.strip() for x in fact)):
            return None
        facts.append(tuple(fact))
    if len(set(facts)) != len(facts):
        return None
    context = (env, projection, provenance, value["task_id"], value.get("episode_id"))
    return context, frozenset(facts)


def delta(before, after):
    return {
        "add": [list(x) for x in sorted(after - before)],
        "remove": [list(x) for x in sorted(before - after)],
    }


def build_state_change_targets(steps, env, target_type, horizon=None):
    """Build post-action OSCP targets for steps j < T-1 on successful trajectories."""
    if target_type not in TARGETS:
        raise ValueError(f"Unknown OSCP target: {target_type!r}")
    if horizon is not None:
        if target_type != "oscp_trace":
            raise ValueError(f"OSCP horizon is only supported for 'oscp_trace', got {target_type!r}")
        if type(horizon) is not int or horizon <= 0:
            raise ValueError(f"OSCP horizon must be None or a positive int, got {horizon!r}")
    if not isinstance(steps, list) or len(steps) < 2:
        return []
    states = []
    context = None
    previous_after = None
    for j, step in enumerate(steps):
        if not isinstance(step, dict):
            return []
        if any(type(step.get(k)) is not bool for k in ("outcome_done", "outcome_truncated", "step_won")):
            return []
        final = j == len(steps) - 1
        if (step["outcome_truncated"] or step["outcome_done"] is not final
                or (final and not step["step_won"]) or (not final and step["step_won"])):
            return []
        before = parse_snapshot(step.get("oscp_state_before"), env)
        after = parse_snapshot(step.get("oscp_state_after"), env)
        if (before is None or after is None or before[0] != after[0]
                or step.get("task_id") != before[0][3]):
            return []
        if context is None:
            context = before[0]
        if context != before[0] or (previous_after is not None and previous_after != before[1]):
            return []
        previous_after = after[1]
        states.append(after[1])
    out = []
    description = (
        "Facts are grounded physical predicates for task-goal entity classes."
        if env == "alfworld"
        else "Facts describe the active product, selected options, and actual purchase commitment, not physical inventory or delivery."
    )
    for j in range(len(states) - 1):
        end_idx = len(states) if horizon is None else min(len(states), j + 1 + horizon)
        if target_type == "oscp_trace":
            payload = [delta(states[k - 1], states[k]) for k in range(j + 1, end_idx)]
            payload = [d for d in payload if d["add"] or d["remove"]]
            count = sum(len(d["add"]) + len(d["remove"]) for d in payload)
        else:
            payload = delta(states[j], states[-1])
            count = len(payload["add"]) + len(payload["remove"])
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        out.append({
            "step": j,
            "instruction": INSTRUCTIONS[target_type] + " " + description,
            "target": text.replace("<", "\\u003c"),
            "n_items": count,
            "type": target_type,
            "prefix_kind": "cumulative_post_action",
            "input_last_step": j,
            "final_step": len(states) - 1,
            "state_projection": context[1],
            "state_provenance": context[2],
            "state_success": True,
            "state_empty": count == 0,
        })
    return out
