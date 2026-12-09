"""Fail-closed, target-only ALFWorld true-state projection (no engine dependency).

Inputs must come from requested TextWorld EnvInfos.facts and the SAME live
AlfredDemangler's ID->display mapping. Never parse observations or infer facts.
The fixed entity universe is grounded at reset, never from future success.
"""
from collections.abc import Mapping

SCHEMA = 'oscp-state-v1'
SIGNATURES = {
    'holds': ('agent', 'object'), 'inreceptacle': ('object', 'receptacle'),
    'isclean': ('object',), 'ishot': ('object',), 'iscool': ('object',),
    'opened': ('receptacle',), 'ison': ('object',),
    'atlocation': ('agent', 'location'),
}
TASKS = frozenset(('pick_and_place_simple', 'look_at_obj_in_light',
                  'pick_clean_then_place_in_recep', 'pick_heat_then_place_in_recep',
                  'pick_cool_then_place_in_recep', 'pick_two_obj_and_place'))


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('missing typed fact name')
    return value.strip()


def _facts(raw, resolve=None):
    if not isinstance(raw, (list, tuple, set, frozenset)):
        raise ValueError('missing full engine facts')
    result = []
    for fact in raw:
        name = _text(getattr(fact, 'name', None)).lower()
        args = getattr(fact, 'arguments', None)
        if not isinstance(args, (list, tuple)):
            raise ValueError('unrecognized engine proposition')
        values = tuple((_text(getattr(a, 'type', None)).lower(),
                        _text(getattr(a, 'name', None))) for a in args)
        # TextWorld 1.7 EnvInfos facts use names already assigned by the live
        # Demangler. Resolve ONLY through that same captured map; raw-ID fixtures
        # are also supported. Never regenerate or guess object display numbers.
        result.append((name, tuple((kind, resolve(identifier) if resolve else identifier)
                                   for kind, identifier in values)))
    return result


class AlfworldStateProjector:
    """A reset-scoped projection; failures yield None, never a valid empty state.

    facts_complete is an explicit backend contract, not inferred from nonempty
    input. Presence of all initial type-grounding facts is additionally required
    at every step, preventing obvious partial snapshots from implying deletions.
    """
    def __init__(self, task_id, task_metadata, id_to_display, initial_facts, *, facts_complete=False):
        self.task_id = task_id
        self.reason = None
        self._ready = False
        self._entities = frozenset()
        self._grounding = frozenset()
        self._names = {}
        try:
            if facts_complete is not True:
                raise ValueError('full engine snapshot not established')
            _text(task_id)
            if not isinstance(task_metadata, Mapping) or task_metadata.get('task_type') not in TASKS:
                raise ValueError('unsupported or missing explicit task_type')
            params = task_metadata.get('pddl_params')
            if not isinstance(params, Mapping) or params.get('object_sliced') not in (False, 0):
                raise ValueError('unsupported slicing or missing explicit pddl_params')
            if not isinstance(id_to_display, Mapping) or not id_to_display:
                raise ValueError('missing live Demangler mapping')
            self._names = {_text(k): _text(v) for k, v in id_to_display.items()}
            self._reverse_names = {}
            for raw_id, display in self._names.items():
                if display in self._reverse_names and self._reverse_names[display] != raw_id:
                    raise ValueError('ambiguous live display-to-ID mapping')
                self._reverse_names[display] = raw_id
            facts = _facts(initial_facts, self._resolve_name)
            roles = [('object_target', 'objecttype', 'object', 'otype')]
            if task_metadata['task_type'] == 'look_at_obj_in_light':
                roles.append(('toggle_target', 'objecttype', 'object', 'otype'))
            else:
                roles.append(('parent_target', 'receptacletype', 'receptacle', 'rtype'))
            if params.get('mrecep_target'):
                roles.append(('mrecep_target', 'objecttype', 'object', 'otype'))
            entities, grounding = set(), set()
            for key, predicate, entity_type, class_type in roles:
                cls = _text(params.get(key))
                expected = (cls + 'Type').casefold()  # PDDL symbols are case-insensitive; no prefix/fuzzy match.
                matches = [(n, a) for n, a in facts if n == predicate and len(a) == 2
                           and a[0][0] == entity_type and a[1][0] == class_type
                           and a[1][1].casefold() == expected]
                if not matches:
                    raise ValueError('missing exact task-class grounding: ' + key)
                if (key == 'object_target' and task_metadata['task_type'] == 'pick_two_obj_and_place'
                        and len({fact[1][0] for fact in matches}) < 2):
                    raise ValueError('two-object goal lacks two distinct grounded instances')
                for fact in matches:
                    entity = fact[1][0]
                    if entity[1] not in self._names:
                        raise ValueError('goal instance absent from live Demangler mapping')
                    entities.add(entity)
                    grounding.add(fact)
            # Distinct same-typed instances must never collapse into one label.
            displays = [(kind, self._names[name]) for kind, name in entities]
            if len(set(displays)) != len(displays):
                raise ValueError('ambiguous live entity display mapping')
            self._entities, self._grounding = frozenset(entities), frozenset(grounding)
            self._ready = True
        except (ValueError, TypeError, AttributeError) as error:
            self.reason = str(error)

    def _resolve_name(self, identifier):
        raw = identifier if identifier in self._names else None
        inverse = self._reverse_names.get(identifier)
        if raw is not None and inverse is not None and raw != inverse:
            raise ValueError('ambiguous raw-ID versus display fact argument')
        return inverse if inverse is not None else (raw if raw is not None else identifier)

    def snapshot(self, raw_facts, *, facts_complete=False):
        if not self._ready or facts_complete is not True:
            if self.reason is None:
                self.reason = 'full engine snapshot not established'
            return None
        try:
            facts = _facts(raw_facts, self._resolve_name)
            if not self._grounding.issubset(set(facts)):
                raise ValueError('incomplete snapshot or changed task-class grounding')
            # Also reject newly appearing class members: reset's universe is fixed.
            for name, args in facts:
                if name in ('objecttype', 'receptacletype') and len(args) == 2:
                    if any(name == n and args[1] == a[1] for n, a in self._grounding):
                        if args[0] not in self._entities:
                            raise ValueError('task entity universe changed after reset')
            flat, used_names = set(), {}
            for name, args in facts:
                if name not in SIGNATURES:  # Excludes new-axiom@ and all bookkeeping.
                    continue
                if tuple(a[0] for a in args) != SIGNATURES[name]:
                    raise ValueError('unexpected physical predicate signature: ' + name)
                # Strict goal-entity scope: no global agent/navigation trace,
                # and no inferred location-to-receptacle joins.
                if not any(a in self._entities for a in args):
                    continue
                row = [name]
                for kind, identifier in args:
                    display = self._names.get(identifier)
                    if display is None:
                        raise ValueError('physical fact argument missing live Demangler mapping')
                    key = (kind, display)
                    if key in used_names and used_names[key] != identifier:
                        raise ValueError('ambiguous physical argument display mapping')
                    used_names[key] = identifier
                    row.extend((kind, display))
                flat.add(tuple(row))
            self.reason = None
            return {'schema': SCHEMA, 'env': 'alfworld', 'task_id': self.task_id,
                    'projection': 'goal_entity_facts_v1', 'provenance': 'textworld.facts.v1',
                    'facts': [list(row) for row in sorted(flat)], 'valid': True}
        except (ValueError, TypeError, AttributeError) as error:
            self.reason = str(error)
            return None
