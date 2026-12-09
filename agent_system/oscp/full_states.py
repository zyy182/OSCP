"""Full future goal-projected state-sequence target ablation (FullStates).

Targets serialize complete task-goal-projected physical fact sets at every
strictly future post-action step until task completion. The same goal entity
projection and trajectory validation rules used by OSCP apply.
"""
from __future__ import annotations

import json
from agent_system.oscp.state_changes import build_state_change_targets, parse_snapshot

TARGET_TYPE = 'full_state_trace'
INSTRUCTION = (
    'Predict the complete task-goal-projected physical fact sets at every strictly '
    'future post-action state, in chronological order through the successful end '
    'of this trajectory. The observed history already includes the current action '
    'and its feedback. Start with the state after the NEXT action, not the current '
    'state. Index the initial pre-action state as 0. Return a JSON list with '
    'state_index and facts for every future state, '
    'including unchanged, repeated and empty fact sets. These are complete states '
    'within the task-goal entity projection, NOT all facts in the global world. '
    'Do not return fact additions/removals or future actions.'
)


def build_full_state_targets(steps, env):
    """At observed after-state s_(j+1), serialize full projected states s_(j+2)..s_T."""
    if env != 'alfworld':
        return []
    validated = build_state_change_targets(steps, env, 'oscp_trace')
    if not validated:
        return []
    if any('step_idx' in s for s in steps):
        if any(type(s.get('step_idx')) is not int or s['step_idx'] != i
               for i, s in enumerate(steps)):
            return []
    states = [parse_snapshot(s['oscp_state_after'], env)[1] for s in steps]
    out = []
    for base in validated:
        j = base['step']
        future = list(range(j + 1, len(states)))
        payload = [{'state_index': k + 1, 'facts': [list(f) for f in sorted(states[k])]}
                   for k in future]
        label = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
        item = dict(base)
        item.update(type=TARGET_TYPE, instruction=INSTRUCTION, target=label,
                    n_items=len(future), state_empty=False,
                    future_state_indices=[k + 1 for k in future],
                    future_empty_fact_states=sum(not states[k] for k in future),
                    future_unchanged_states=sum(states[k] == states[k-1] for k in future),
                    future_unique_fact_sets=len({states[k] for k in future}))
        out.append(item)
    return out
