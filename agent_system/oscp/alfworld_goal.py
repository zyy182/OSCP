"""Strict target-metadata adapter for the six native ALFWorld symbolic goals.

No filename, natural-language goal, walkthrough, winning instance or policy is
consulted. This identifies fixed goal ENTITY CLASSES, not necessary state changes.
The accepted fragment is typed existential conjunction with one explicit object
inequality for the two-object family. Other formulas fail closed.
"""
from collections import Counter
from collections.abc import Mapping
import hashlib
import json
import re

TASKS = frozenset(('pick_and_place_simple', 'look_at_obj_in_light',
                  'pick_clean_then_place_in_recep', 'pick_heat_then_place_in_recep',
                  'pick_cool_then_place_in_recep', 'pick_two_obj_and_place'))
SOURCE = 'game.tw-pddl.pddl_problem/:goal'


def _require(value, message):
    if not value:
        raise ValueError('ALF symbolic goal: ' + message)


def _parse(text):
    _require(isinstance(text, str) and 0 < len(text) <= 4 * 1024 ** 2, 'missing/oversize PDDL problem')
    tokens = re.findall(r'\(|\)|[^\s()]+', re.sub(r';[^\n]*', '', text))
    _require(len(tokens) <= 150000, 'PDDL token bound exceeded')
    roots, stack = [], []
    for token in tokens:
        if token == '(':
            node = []
            (stack[-1] if stack else roots).append(node)
            stack.append(node)
            _require(len(stack) <= 64, 'PDDL nesting bound exceeded')
        elif token == ')':
            _require(bool(stack), 'unbalanced closing parenthesis')
            stack.pop()
        else:
            _require(bool(stack), 'symbol outside PDDL form')
            stack[-1].append(token.casefold())
    _require(not stack and len(roots) == 1, 'unbalanced or multiple PDDL forms')
    return roots[0]


def _typed(items, *, variables):
    _require(isinstance(items, list) and bool(items) and all(isinstance(x, str) for x in items),
             'invalid typed declaration')
    result, pending, index = {}, [], 0
    while index < len(items):
        name = items[index]
        if name == '-':
            _require(pending and index + 1 < len(items), 'missing declaration type')
            kind = items[index + 1]
            _require(re.fullmatch(r'[a-z][a-z0-9_-]*', kind), 'invalid declaration type')
            for item in pending:
                _require(item not in result, 'duplicate declaration')
                result[item] = kind
            pending = []; index += 2
        else:
            pattern = r'\?[a-z][a-z0-9_-]*' if variables else r'[a-z][a-z0-9_|.+-]*'
            _require(re.fullmatch(pattern, name), 'invalid typed symbol')
            _require(name not in pending, 'duplicate declaration')
            pending.append(name); index += 1
    _require(not pending, 'untyped declaration')
    return result


def _formula(goal, constants):
    variables, atoms = {}, []
    def visit(node, scope):
        _require(isinstance(node, list) and bool(node) and isinstance(node[0], str), 'malformed goal expression')
        op = node[0]
        if op == 'and':
            _require(len(node) >= 2, 'empty conjunction')
            for child in node[1:]:
                visit(child, scope)
        elif op == 'exists':
            _require(len(node) == 3, 'invalid existential form')
            declarations = _typed(node[1], variables=True)
            _require(not set(scope).intersection(declarations), 'shadowed goal variable')
            nested = dict(scope)
            for name, kind in declarations.items():
                identifier = len(variables)
                variables[identifier] = kind
                nested[name] = identifier
            visit(node[2], nested)
        elif op == 'not':
            _require(len(node) == 2 and isinstance(node[1], list) and len(node[1]) == 3 and node[1][0] == '=',
                     'only explicit two-object inequality is supported')
            left, right = node[1][1:]
            _require(isinstance(left, str) and isinstance(right, str) and left in scope and right in scope
                     and scope[left] != scope[right], 'invalid object inequality')
            _require(variables[scope[left]] == variables[scope[right]] == 'object', 'non-object inequality')
            atoms.append(('distinct', *sorted((scope[left], scope[right]))))
        else:
            signatures = {'inreceptacle': ('object', 'receptacle'), 'objecttype': ('object', 'otype'),
                          'receptacletype': ('receptacle', 'rtype'), 'cleanable': ('object',),
                          'heatable': ('object',), 'coolable': ('object',), 'isclean': ('object',),
                          'ishot': ('object',), 'iscool': ('object',), 'toggleable': ('object',),
                          'istoggled': ('object',), 'holds': ('agent', 'object'),
                          'receptacleatlocation': ('receptacle', 'location'), 'atlocation': ('agent', 'location')}
            _require(op in signatures and len(node) == len(signatures[op]) + 1, 'unsupported goal predicate/arity')
            values = []
            for symbol, kind in zip(node[1:], signatures[op]):
                _require(isinstance(symbol, str), 'nested goal argument')
                if kind in ('otype', 'rtype'):
                    _require(symbol in constants and constants[symbol] == kind and
                             re.fullmatch(r'[a-z][a-z0-9]*type', symbol) and 'sliced' not in symbol,
                             'missing/unsupported declared class constant')
                    values.append(symbol)
                else:
                    _require(symbol in scope and variables[scope[symbol]] == kind, 'free or wrongly typed goal argument')
                    values.append(scope[symbol])
            atoms.append((op, *values))
    visit(goal, {})
    _require(len(variables) <= 6, 'extra goal variables')
    return variables, set(atoms)


def extract_goal_metadata(game_json, task_type):
    """Return canonical pddl_params + hashed symbolic-goal provenance, or raise.

    Only pddl_problem and pddl_domain are accessed from game_json. The latter is
    hashed for audit; matching the actual engine domain remains a native CPU gate.
    All output is privileged target metadata, never policy input.
    """
    _require(isinstance(game_json, Mapping) and isinstance(task_type, str) and task_type in TASKS,
             'missing game or unsupported task_type')
    problem = game_json.get('pddl_problem')
    tree = _parse(problem)
    _require(len(tree) >= 3 and tree[0] == 'define' and isinstance(tree[1], list) and
             len(tree[1]) == 2 and tree[1][0] == 'problem' and isinstance(tree[1][1], str), 'not a PDDL problem')
    sections = {}
    for section in tree[2:]:
        _require(isinstance(section, list) and section and isinstance(section[0], str) and
                 section[0] in (':domain', ':objects', ':init', ':goal') and section[0] not in sections,
                 'unsupported/duplicate problem section')
        sections[section[0]] = section[1:]
    _require(set(sections) == {':domain', ':objects', ':init', ':goal'} and
             sections[':domain'] == ['alfred'] and len(sections[':goal']) == 1, 'missing/invalid problem sections')
    constants = _typed(sections[':objects'], variables=False)
    goal = sections[':goal'][0]
    variables, atoms = _formula(goal, constants)
    by_kind = {kind: [v for v, t in variables.items() if t == kind] for kind in set(variables.values())}
    params = {'object_target': '', 'parent_target': '', 'toggle_target': '', 'mrecep_target': '', 'object_sliced': False}
    def unique_atom(predicate):
        matches = [a for a in atoms if a[0] == predicate]
        _require(len(matches) == 1, 'ambiguous/missing ' + predicate)
        return matches[0]
    def class_for(predicate, entity):
        matches = [a[2] for a in atoms if a[:2] == (predicate, entity)]
        _require(len(matches) == 1, 'ambiguous/missing goal entity class')
        return matches[0]
    if task_type == 'look_at_obj_in_light':
        _require(Counter(variables.values()) == Counter({'object': 2, 'receptacle': 1, 'agent': 2, 'location': 1}),
                 'light goal quantifier/types differ from supported native formula')
        _, holding_agent, obj = unique_atom('holds')
        _, lamp = unique_atom('istoggled')
        _, visiting_agent, location = unique_atom('atlocation')
        recep = by_kind['receptacle'][0]
        _require(obj != lamp and holding_agent != visiting_agent, 'light goal aliases independent roles')
        obj_class = class_for('objecttype', obj); lamp_class = class_for('objecttype', lamp)
        expected = {('holds', holding_agent, obj), ('objecttype', obj, obj_class),
                    ('objecttype', lamp, lamp_class), ('toggleable', lamp), ('istoggled', lamp),
                    ('receptacleatlocation', recep, location), ('atlocation', visiting_agent, location),
                    ('inreceptacle', lamp, recep)}
        params.update(object_target=obj_class[:-4], toggle_target=lamp_class[:-4])
    else:
        two = task_type == 'pick_two_obj_and_place'
        _require(Counter(variables.values()) == Counter({'object': 2 if two else 1, 'receptacle': 1}),
                 'place goal quantifier/types differ from supported native formula')
        objects, recep = by_kind['object'], by_kind['receptacle'][0]
        classes = {class_for('objecttype', obj) for obj in objects}
        _require(len(classes) == 1, 'two-object goal classes disagree')
        obj_class = next(iter(classes)); recep_class = class_for('receptacletype', recep)
        expected = {('receptacletype', recep, recep_class)}
        for obj in objects:
            expected.update({('objecttype', obj, obj_class), ('inreceptacle', obj, recep)})
        states = {'pick_clean_then_place_in_recep': ('cleanable', 'isclean'),
                  'pick_heat_then_place_in_recep': ('heatable', 'ishot'),
                  'pick_cool_then_place_in_recep': ('coolable', 'iscool')}
        if task_type in states:
            expected.update((predicate, objects[0]) for predicate in states[task_type])
        if two:
            expected.add(('distinct', *sorted(objects)))
        params.update(object_target=obj_class[:-4], parent_target=recep_class[:-4])
    _require(atoms == expected, 'goal formula does not exactly match task family')
    canonical = json.dumps(goal, separators=(',', ':'), ensure_ascii=True).encode()
    domain = game_json.get('pddl_domain')
    _require(isinstance(domain, str) and 0 < len(domain) <= 4 * 1024 ** 2, 'missing/oversize native domain')
    return {'task_type': task_type, 'pddl_params': params,
            'goal_metadata_provenance': {'schema': 'alfworld-symbolic-goal-v1', 'source': SOURCE,
                'task_type_source': 'traj_data.json/task_type',
                'pddl_problem_sha256': hashlib.sha256(problem.encode()).hexdigest(),
                'pddl_domain_sha256': hashlib.sha256(domain.encode()).hexdigest(),
                'goal_ast_sha256': hashlib.sha256(canonical).hexdigest()}}
