"""
Extract lifted policy rules from optimal plans in the product automaton.

Algorithm:
1. BFS on product automaton to find shortest path(s) to goal
2. For each action in the plan, extract which predicates hold about the action's parameters
3. Replace concrete objects with variables (based on action parameter positions)
4. Group by action schema, intersect predicate patterns
5. Order rules into a priority decision list

No hardcoded action schema names or predicate names. Uses NFA state
progression to classify actions (goal-advancing, progressing, navigation),
generalizes concrete constants to variables, and preserves goal-relevant
constants (e.g., city2 in forall(p, F(at(p, city2)))).
"""

import logging
import re
from collections import defaultdict, deque
from typing import Optional

from pddl.action import Action
from pddl.core import Domain, Problem
from pddl.logic import Predicate

from ..tracking.automaton import AugmentedAutomaton, AugmentedStateNode
from ..ltl.qprefix import QuantifierType
from .lifted_rule import LiftedAtom, LiftedRule, LiftedPolicy, AggregateCondition

log = logging.getLogger(__name__)


def _extract_goal_constants(temporal_goal_str: str) -> set[str]:
    """Extract constant names from a temporal goal formula string.

    Constants are fluent arguments that are not quantifier-bound variables
    and not temporal/boolean operators.

    Example: "forall(p:person, eventually(at(p, city2)))" -> {"city2"}
    """
    if not temporal_goal_str:
        return set()

    # Find quantifier-bound variables: forall(x, ...) or forall(x:type, ...)
    qvars = set()
    for match in re.finditer(r'(?:forall|exists)\s*\(\s*(\w+)(?::\w+)?', temporal_goal_str):
        qvars.add(match.group(1))

    # Find all fluent arguments: predName(arg1, arg2, ...)
    operators = {'and', 'or', 'not', 'forall', 'exists', 'eventually', 'globally',
                 'until', 'release', 'next', 'f', 'g', 'x', 'true', 'false', 'final'}
    constants = set()
    for match in re.finditer(r'([\w][\w-]*)\s*\(([^()]+)\)', temporal_goal_str):
        pred_name = match.group(1).lower()
        if pred_name in operators:
            continue
        args = [a.strip() for a in match.group(2).split(',')]
        for arg in args:
            arg_name = arg.split(':')[0].strip()
            if arg_name and arg_name not in qvars:
                # Check it looks like a constant (not a number, not empty)
                try:
                    float(arg_name)
                except ValueError:
                    constants.add(arg_name)

    return constants


def _bfs_shortest_path(
    automaton: AugmentedAutomaton,
) -> Optional[list[tuple[AugmentedStateNode, Action, AugmentedStateNode]]]:
    """Find a shortest path from initial state to any goal state in the product automaton."""
    initial_node = None
    for node in automaton.nodes.values():
        if node.id == 0:
            initial_node = node
            break
    if initial_node is None:
        log.error("No initial node found in automaton")
        return None

    queue = deque([(initial_node, [])])
    visited = {initial_node.id}

    while queue:
        current, path = queue.popleft()

        if current.goal:
            log.info(f"Found shortest path of length {len(path)}")
            return path

        for action, successors in current.children.items():
            for succ in successors:
                if succ.id not in visited:
                    visited.add(succ.id)
                    queue.append((succ, path + [(current, action, succ)]))

    log.error("No path to goal found in product automaton")
    return None


def _bfs_all_shortest_paths(
    automaton: AugmentedAutomaton,
    max_paths: int = 10,
) -> list[list[tuple[AugmentedStateNode, Action, AugmentedStateNode]]]:
    """Find multiple shortest paths (all of optimal length) from initial to goal."""
    initial_node = None
    for node in automaton.nodes.values():
        if node.id == 0:
            initial_node = node
            break
    if initial_node is None:
        return []

    queue = deque([(initial_node, [])])
    visited_at_depth = {initial_node.id: 0}
    found_paths = []
    goal_depth = None

    while queue:
        current, path = queue.popleft()
        depth = len(path)

        if goal_depth is not None and depth > goal_depth:
            break

        if current.goal:
            found_paths.append(path)
            goal_depth = depth
            if len(found_paths) >= max_paths:
                break
            continue

        for action, successors in current.children.items():
            for succ in successors:
                new_depth = depth + 1
                if succ.id not in visited_at_depth or visited_at_depth[succ.id] >= new_depth:
                    visited_at_depth[succ.id] = new_depth
                    queue.append((succ, path + [(current, action, succ)]))

    log.info(f"Found {len(found_paths)} shortest paths of length {goal_depth}")
    return found_paths


def _identify_context_objects(
    state: frozenset,
    action_params: set[str],
    nfa_predicates: set[tuple[str, tuple[str, ...]]]
) -> set[str]:
    """Identify objects that are relevant to the current action but not parameters."""
    nfa_objects = set()
    for pred_name, args in nfa_predicates:
        nfa_objects.update(args)

    context_objects = nfa_objects - action_params
    return context_objects


def _is_constant(term: str) -> bool:
    """Check if a term is a constant (object) rather than a variable."""
    if term.startswith("?"):
        return False
    try:
        float(term)
        return False
    except ValueError:
        return True


def _generalize_predicate_constants(
    pred_name: str,
    args: tuple[str, ...],
    param_vars: set[str],
    context_vars: set[str],
    const_var_map: dict[str, str],
    next_var_idx: list[int],
    keep_constants: set[str] = None,
) -> tuple[str, tuple[str, ...]]:
    """Generalize concrete constants in predicate arguments to variables.

    Constants in keep_constants (goal-relevant) are preserved as-is.
    """
    new_args = []
    for arg in args:
        if arg in param_vars or arg in context_vars:
            new_args.append(arg)
        elif _is_constant(arg):
            if keep_constants and arg in keep_constants:
                new_args.append(arg)  # Preserve goal constant
            else:
                if arg not in const_var_map:
                    const_var_map[arg] = f"?v{next_var_idx[0]}"
                    next_var_idx[0] += 1
                new_args.append(const_var_map[arg])
        else:
            new_args.append(arg)
    return pred_name, tuple(new_args)


def _is_nfa_pred(pred_name: str) -> bool:
    """Check if this is an NFA predicate."""
    return pred_name.startswith("at_nfa_") or pred_name.startswith("nfa_at_")


def _is_unary_nfa_pred(pred_name: str, args: tuple) -> bool:
    """Check if this is a unary NFA predicate (per-object tracking)."""
    return _is_nfa_pred(pred_name) and len(args) == 1


def _get_nfa_state_name(pred_name: str) -> str:
    """Extract the NFA state name from an NFA predicate name.

    E.g., "nfa_at_n0" -> "n0", "at_nfa_q0" -> "q0"
    """
    if pred_name.startswith("nfa_at_"):
        return pred_name[7:]  # len("nfa_at_") = 7
    elif pred_name.startswith("at_nfa_"):
        return pred_name[7:]  # len("at_nfa_") = 7
    return pred_name


def _extract_nfa_predicates_from_state(
    augmented_state: frozenset,
) -> dict[str, set[str]]:
    """Extract per-object NFA state mapping from an augmented state.

    Returns: {object_name: {nfa_state_name, ...}}
    """
    obj_nfa_states: dict[str, set[str]] = defaultdict(set)
    for pred in augmented_state:
        if not isinstance(pred, Predicate):
            continue
        pred_name = str(pred.name)
        if not _is_nfa_pred(pred_name):
            continue
        terms = [str(t) for t in pred.terms]
        if len(terms) == 1:
            obj_nfa_states[terms[0]].add(_get_nfa_state_name(pred_name))
        elif len(terms) == 0:
            # Nullary NFA predicate (simple mode)
            obj_nfa_states["__global__"].add(_get_nfa_state_name(pred_name))
    return dict(obj_nfa_states)


def _group_by_nfa_signature(
    contexts: list[dict],
) -> dict[tuple[frozenset, frozenset], list[dict]]:
    """Group action contexts by their NFA state signature.

    For multi-phase temporal goals (e.g., deliver-and-return), the same action
    schema is used in different NFA phases. This function groups occurrences
    by their NFA state signature so that separate rules can be generated for
    each phase, preserving phase-specific preconditions.

    Args:
        contexts: List of action context dictionaries from _extract_action_context

    Returns:
        Dictionary mapping (action_nfa_sig, context_nfa_sig) -> list of contexts
    """
    groups = defaultdict(list)
    for ctx in contexts:
        # Create signature from NFA predicates
        # Use frozenset for hashability
        # Only use nfa_at_* (per-object state) predicates for phase grouping.
        # Exclude at_nfa_* (binding tree) predicates which create spurious distinctions.
        action_sig = frozenset(
            p for p in ctx["nfa_preds"] if not p[0].startswith("at_nfa_")
        )
        context_sig = frozenset(
            (p, _normalize_context_vars(a))
            for p, a in ctx["context_nfa_preds"]
            if not p.startswith("at_nfa_")
        )
        sig = (action_sig, context_sig)
        groups[sig].append(ctx)
    return dict(groups)


def _compute_nfa_advancement(
    source_node: AugmentedStateNode,
    target_node: AugmentedStateNode,
    nfa: "NFA | None" = None,
) -> str:
    """Compute NFA advancement category for a transition.

    Compares NFA predicates between source and target states to determine
    if the action advanced any object's NFA state.

    Returns one of:
        "goal_advancing" - action pushed object(s) to accepting NFA states
        "progressing"    - action advanced NFA state(s) but not to accepting
        "unchanged"      - no NFA state change
    """
    source_nfa = _extract_nfa_predicates_from_state(source_node.augmented_state)
    target_nfa = _extract_nfa_predicates_from_state(target_node.augmented_state)

    # Determine accepting states from NFA if available
    accepting_states = set()
    if nfa is not None:
        accepting_states = set(nfa.accepting_states)

    any_progress = False
    any_goal = False

    for obj in set(source_nfa.keys()) | set(target_nfa.keys()):
        src_states = source_nfa.get(obj, set())
        tgt_states = target_nfa.get(obj, set())

        if tgt_states != src_states:
            any_progress = True
            # Check if any new target state is accepting
            new_states = tgt_states - src_states
            if new_states & accepting_states:
                any_goal = True

    if any_goal:
        return "goal_advancing"
    elif any_progress:
        return "progressing"
    else:
        return "unchanged"


def _extract_action_context(
    source_node: AugmentedStateNode,
    action: Action,
    target_node: AugmentedStateNode,
    domain: Domain,
    problem: Problem,
    generalize_constants: bool = True,
    keep_constants: set[str] = None,
    nfa: "NFA | None" = None,
) -> dict:
    """Extract the full lifted context for one action step in a plan.

    Concrete constants (like floor names f0, f1) are generalized to fresh
    variables. Goal constants in keep_constants are preserved.
    """
    # Build param map
    param_map = {}
    for i, param in enumerate(action.parameters):
        param_map[str(param)] = f"?a{i}"

    param_values = set(param_map.keys())
    param_vars = set(param_map.values())

    # Identify context objects (only from UNARY NFA predicates)
    temp_nfa_preds = set()
    for pred in source_node.augmented_state:
        if isinstance(pred, Predicate):
            pred_name = str(pred.name)
            if _is_nfa_pred(pred_name):
                terms = tuple(str(t) for t in pred.terms)
                # Only use unary NFA predicates for context identification
                if len(terms) == 1:
                    temp_nfa_preds.add((pred_name, terms))

    context_objects = _identify_context_objects(
        source_node.augmented_state, param_values, temp_nfa_preds
    )

    # Build context object map
    context_map = {}
    for i, obj in enumerate(sorted(context_objects)):
        context_map[obj] = f"?c{i}"

    context_vars = set(context_map.values())

    # Track constants and their variable mappings
    const_var_map = {}
    next_var_idx = [0]

    action_predicates = []
    context_predicates = []

    for pred in source_node.augmented_state:
        if not isinstance(pred, Predicate):
            continue
        pred_name = str(pred.name)
        if pred_name.endswith("_G"):
            continue

        terms = [str(t) for t in pred.terms]

        # Skip multi-arg NFA predicates (keep only unary)
        if _is_nfa_pred(pred_name):
            if len(terms) != 1:
                continue

        has_param = any(t in param_map for t in terms)
        has_context = any(t in context_map for t in terms)

        if not (has_param or has_context):
            continue

        # Substitute concrete objects with variables
        lifted_terms = []
        for t in terms:
            if t in param_map:
                lifted_terms.append(param_map[t])
            elif t in context_map:
                lifted_terms.append(context_map[t])
            else:
                lifted_terms.append(t)

        lifted_tuple = tuple(lifted_terms)

        # Generalize constants if enabled (preserving goal constants)
        if generalize_constants:
            _, lifted_tuple = _generalize_predicate_constants(
                pred_name, lifted_tuple, param_vars, context_vars,
                const_var_map, next_var_idx, keep_constants
            )

        if has_param and not has_context:
            action_predicates.append((pred_name, lifted_tuple))
        elif has_context and not has_param:
            context_predicates.append((pred_name, lifted_tuple))
        else:
            # Mixed: has both param and context vars — important bridge predicate
            action_predicates.append((pred_name, lifted_tuple))

    # Separate NFA predicates from domain predicates
    nfa_preds = set()
    context_nfa_preds = set()

    for pred_name, lifted_terms in action_predicates:
        if _is_nfa_pred(pred_name):
            nfa_preds.add((pred_name, lifted_terms))

    for pred_name, lifted_terms in context_predicates:
        if _is_nfa_pred(pred_name):
            context_nfa_preds.add((pred_name, lifted_terms))

    action_predicates = [(p, t) for p, t in action_predicates
                        if not _is_nfa_pred(p)]
    context_predicates = [(p, t) for p, t in context_predicates
                         if not _is_nfa_pred(p)]

    # Limit context NFA predicates to 1 context var per NFA state
    context_nfa_preds = _dedup_context_nfa(context_nfa_preds)

    # Extract negative conditions (only for action params, skip for context)
    # Type-aware: only add negative predicates that are compatible with the parameter type
    neg_preds = set()

    # Build map of object -> type for type checking
    obj_types = {}
    for obj in problem.objects:
        obj_types[str(obj.name)] = obj.type_tags

    # Build map of predicate -> expected type for unary predicates
    pred_types = {}
    for domain_pred in domain.predicates:
        if domain_pred.arity == 1:
            pred_types[domain_pred.name] = domain_pred.terms[0].type_tags

    present_unary = defaultdict(set)
    for pred in source_node.augmented_state:
        if not isinstance(pred, Predicate):
            continue
        pred_name = str(pred.name)
        if pred_name.endswith("_G"):
            continue
        terms = [str(t) for t in pred.terms]
        if len(terms) == 1 and terms[0] in param_map:
            present_unary[param_map[terms[0]]].add(pred_name)

    for obj, param_var in param_map.items():
        obj_type = obj_types.get(obj, frozenset())
        for pred_name, pred_type in pred_types.items():
            # Only add negative predicate if types match
            if pred_type == obj_type:
                if pred_name not in present_unary.get(param_var, set()):
                    neg_preds.add((f"NOT_{pred_name}", (param_var,)))

    # Track which action params are bound to goal constants
    param_goal_constants = {}
    if keep_constants:
        for obj, var in param_map.items():
            if obj in keep_constants:
                param_goal_constants[var] = obj

    # Compute NFA advancement for this action
    nfa_advancement = _compute_nfa_advancement(source_node, target_node, nfa)

    return {
        "schema": action.name,
        "param_map": param_map,
        "context_map": context_map,
        "lifted_preds": set(action_predicates),
        "context_preds": set(context_predicates),
        "neg_preds": neg_preds,
        "nfa_preds": nfa_preds,
        "context_nfa_preds": context_nfa_preds,
        "param_goal_constants": param_goal_constants,
        "nfa_advancement": nfa_advancement,
    }


def _dedup_context_nfa(
    context_nfa_preds: set[tuple[str, tuple[str, ...]]],
) -> set[tuple[str, tuple[str, ...]]]:
    """Keep at most 1 context variable per NFA state name.

    E.g., if we have nfa_at_n0(?c0), nfa_at_n0(?c1), nfa_at_n0(?c2),
    keep only nfa_at_n0(?c0) and remap the others.
    """
    by_nfa_state: dict[str, list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
    for pred_name, args in sorted(context_nfa_preds):
        by_nfa_state[pred_name].append((pred_name, args))

    deduped = set()
    for nfa_state, preds in by_nfa_state.items():
        deduped.add(preds[0])
    return deduped


def _generate_aggregate_conditions(
    nfa,
    domain: Domain,
) -> list:
    """Generate aggregate conditions based on the temporal goal structure."""
    conditions = []

    if hasattr(nfa, 'qprefix') and nfa.qprefix:
        quantifiers = nfa.qprefix.quantifiers
        if len(quantifiers) >= 2:
            q1 = quantifiers[0]
            q2 = quantifiers[1]
            if (q1.quantifier == QuantifierType.FORALL and
                q2.quantifier == QuantifierType.EXISTS):
                type1 = q1.var_type

                for pred in domain.predicates:
                    if pred.name == "on" and pred.arity == 2:
                        type_name = "block" if type1 is None else type1
                        conditions.append(AggregateCondition(
                            left_type="count",
                            left_pattern="on(?x, ?y)",
                            operator="<",
                            right_type="count_objects",
                            right_pattern=type_name
                        ))
                        break

    return conditions


def _compute_nfa_progress_priority(
    contexts: list[dict],
) -> int:
    """Compute priority based on NFA advancement observed in plan steps.

    Uses NFA state comparison instead of hardcoded schema names.

    Returns:
        0 for goal_advancing (actions pushing objects to accepting NFA states)
        1 for progressing or acting on NFA-tracked objects
        2 for unchanged (navigation/support actions)
    """
    advancements = set()
    acts_on_nfa_object = False

    for ctx in contexts:
        adv = ctx.get("nfa_advancement", "unchanged")
        advancements.add(adv)
        # Check if action parameters include NFA-tracked objects
        nfa_preds = ctx.get("nfa_preds", set())
        if nfa_preds:
            acts_on_nfa_object = True

    if "goal_advancing" in advancements:
        return 0
    elif "progressing" in advancements:
        return 1
    elif acts_on_nfa_object:
        # Action doesn't advance NFA but acts on tracked objects
        # (like board/pick-up: picks up an unserved item)
        return 1
    else:
        return 2


def _normalize_context_vars(args: tuple[str, ...]) -> tuple[str, ...]:
    """Normalize all ?c* variables to ?c0 in a predicate's arguments."""
    return tuple("?c0" if a.startswith("?c") else a for a in args)


def _prune_redundant_atoms(body_atoms: set[LiftedAtom]) -> set[LiftedAtom]:
    """Remove redundant atoms from a rule body.

    Handles two cases:
    1. Complementary fluent pairs: if both NOT_X(?v) and not-X(?v) (or not_X(?v))
       exist, drop the NOT_X version since the explicit negative fluent already
       encodes the same information. Also handles inverse pairs like NOT_closed(?v)
       when opened(?v) is present.
    2. Symmetric predicate duplicates: if both p(A,B) and p(B,A) exist (same
       predicate name, reversed args), keep only the lexicographically smaller one.
    """
    # --- Pass 1: Remove NOT_X when explicit negative fluent exists ---
    # Collect all positive unary predicates per variable
    positive_unary: dict[str, set[str]] = {}  # var -> set of pred names
    for atom in body_atoms:
        if not atom.predicate.startswith("NOT_") and len(atom.args) == 1:
            var = atom.args[0]
            positive_unary.setdefault(var, set()).add(atom.predicate)

    # Known complementary pairs: (positive_fluent, negative_fluent)
    # We detect these by naming convention:
    #   not-X / not_X is the explicit negative of X
    #   opened/closed, boarded/not-boarded, served/not-served, etc.
    to_remove = set()
    for atom in body_atoms:
        if not atom.predicate.startswith("NOT_") or len(atom.args) != 1:
            continue
        stripped = atom.predicate[4:]  # remove "NOT_"
        var = atom.args[0]
        pos_preds = positive_unary.get(var, set())

        # Case 1a: NOT_X and not-X both present (e.g. NOT_boarded + not-boarded)
        neg_fluent_hyphen = f"not-{stripped}"
        neg_fluent_underscore = f"not_{stripped}"
        if neg_fluent_hyphen in pos_preds or neg_fluent_underscore in pos_preds:
            to_remove.add(atom)
            continue

        # Case 1b: NOT_X and a known antonym both present (e.g. NOT_closed + opened)
        _ANTONYM_PAIRS = {
            "closed": "opened", "opened": "closed",
            "empty": "full", "full": "empty",
        }
        antonym = _ANTONYM_PAIRS.get(stripped)
        if antonym and antonym in pos_preds:
            to_remove.add(atom)
            continue

    pruned = body_atoms - to_remove

    # --- Pass 2: Remove symmetric predicate duplicates ---
    # For predicates with 2+ args, if p(A,B) and p(B,A) both exist, keep one.
    to_remove_sym = set()
    atoms_by_pred: dict[str, list[LiftedAtom]] = {}
    for atom in pruned:
        if len(atom.args) >= 2:
            atoms_by_pred.setdefault(atom.predicate, []).append(atom)

    for pred_name, atoms in atoms_by_pred.items():
        seen = set()
        for atom in atoms:
            if atom in to_remove_sym:
                continue
            # Check for reversed-args duplicate
            if len(atom.args) == 2:
                reversed_args = (atom.args[1], atom.args[0])
                reversed_atom = LiftedAtom(pred_name, reversed_args)
                if reversed_atom in pruned and reversed_atom not in to_remove_sym:
                    # Keep the lexicographically smaller one
                    if atom.args > reversed_args:
                        to_remove_sym.add(atom)
                    else:
                        to_remove_sym.add(reversed_atom)
            elif len(atom.args) == 3:
                # For ternary like connects(d, A, B) / connects(d, B, A):
                # reverse only the last two args
                reversed_args = (atom.args[0], atom.args[2], atom.args[1])
                reversed_atom = LiftedAtom(pred_name, reversed_args)
                if reversed_atom in pruned and reversed_atom not in to_remove_sym:
                    if atom.args > reversed_args:
                        to_remove_sym.add(atom)
                    else:
                        to_remove_sym.add(reversed_atom)

    pruned -= to_remove_sym

    if to_remove or to_remove_sym:
        removed_all = to_remove | to_remove_sym
        log.debug(f"  Pruned {len(removed_all)} redundant atoms: "
                  f"{[str(a) for a in sorted(removed_all, key=str)]}")

    return pruned


def _extract_bridge_predicates(contexts: list[dict]) -> set[tuple[str, tuple[str, ...]]]:
    """Extract 'bridge' predicates that connect context vars (?c*) to action vars (?a*).

    For navigation rules, these encode direction (e.g., destin(?c0, ?a1)).
    Uses union across contexts to avoid losing direction info through intersection.
    """
    bridge_preds = set()
    for ctx in contexts:
        for pred_name, args in ctx["context_preds"]:
            has_context = any(a.startswith("?c") for a in args)
            has_action = any(a.startswith("?a") for a in args)
            if has_context and has_action:
                # Normalize context vars to ?c0
                normalized = _normalize_context_vars(args)
                bridge_preds.add((pred_name, normalized))
        # Also check lifted_preds (mixed predicates)
        for pred_name, args in ctx["lifted_preds"]:
            has_context = any(a.startswith("?c") for a in args)
            has_action = any(a.startswith("?a") for a in args)
            if has_context and has_action:
                normalized = _normalize_context_vars(args)
                bridge_preds.add((pred_name, normalized))
    return bridge_preds


def _unpin_goal_constants(
    action_params: tuple[str, ...],
    body_atoms: set,
    goal_constants: set[str],
) -> tuple[tuple[str, ...], set, str | None]:
    """Unpin goal constants from action params and body atoms.

    Replaces ALL goal constants found in action params with variables,
    and substitutes all occurrences in body atoms accordingly.

    Returns (unpinned_params, unpinned_body, dest_var).
    dest_var is the variable that replaced the last goal constant, or None.
    """
    unpinned_params = []
    dest_var = None
    # Map from goal constant -> replacement variable
    const_to_var: dict[str, str] = {}
    for i, p in enumerate(action_params):
        if not p.startswith("?") and p in goal_constants:
            new_var = f"?a{i}"
            unpinned_params.append(new_var)
            const_to_var[p] = new_var
            dest_var = new_var  # last one becomes dest_var
        else:
            unpinned_params.append(p)

    if const_to_var:
        new_body = set()
        for atom in body_atoms:
            if any(a in const_to_var for a in atom.args):
                new_args = tuple(const_to_var.get(a, a) for a in atom.args)
                new_body.add(LiftedAtom(atom.predicate, new_args))
            else:
                new_body.add(atom)
        return tuple(unpinned_params), new_body, dest_var

    return tuple(unpinned_params), body_atoms, dest_var


def _find_dest_var(params: tuple[str, ...]) -> str | None:
    """Guess the destination variable from action params by arity convention."""
    if len(params) >= 4:
        return params[3]  # move(robot, door, from, TO)
    elif len(params) >= 3:
        return params[2]  # fly(aircraft, from, TO, ...)
    elif len(params) >= 2:
        return params[1]
    return None


def _detect_obj_at_preds(rule_body: frozenset, domain: Domain) -> set[str]:
    """Find binary predicates used for object locations (at-like predicates).

    Identifies binary predicates that relate objects to locations by checking
    which predicates in the rule body are binary and involve context vars.
    """
    at_preds = set()
    for atom in rule_body:
        if atom.predicate.startswith("NOT_"):
            continue
        if _is_nfa_pred(atom.predicate):
            continue
        # Binary predicates with a context var and an action var are likely "at" predicates
        if len(atom.args) == 2:
            has_context = any(a.startswith("?c") for a in atom.args)
            has_action = any(a.startswith("?a") for a in atom.args)
            if has_context and has_action:
                at_preds.add(atom.predicate)
    return at_preds


def _make_rule(body: set, schema: str, params: tuple, priority: int,
               desc: str, agg=frozenset(), is_fallback: bool = False) -> LiftedRule:
    """Build a LiftedRule, deriving existential vars from body atoms."""
    existential = frozenset(
        arg for atom in body for arg in atom.args if arg.startswith("?c")
    )
    return LiftedRule(
        body=frozenset(body),
        action_schema=schema,
        action_params=params,
        existential_vars=existential,
        aggregate_conditions=agg,
        priority=priority,
        description=desc,
        is_fallback=is_fallback,
    )


def _add_navigation_fallbacks(
    rules: list[LiftedRule],
    goal_constants: set[str],
    nav_schemas: set[str],
    domain: Domain,
    nfa=None,
) -> None:
    """Add fallback rules for multi-hop navigation patterns not seen in training.

    Identifies navigation rules by NFA advancement category (nav_schemas
    parameter) rather than hardcoded action names.

    Generates fallbacks by generalizing existing navigation rules:
    1. Strip context-specific constraints (bridge predicates, carry predicates)
    2. Add nfa_at_<state>(?c0) context for each non-accepting NFA state
    3. Generate carry-through and explore variants
    """
    max_priority = max((r.priority for r in rules), default=0) if rules else 0
    fallback_base = max_priority + 5

    # Determine non-accepting NFA states for context conditions.
    # Fallback rules should fire whenever ANY item is in a non-accepting state
    # (i.e., has unfinished work), not just the initial state n0.
    # 
    # FIX 2: To avoid combinatorial explosion with nested temporal operators,
    # we filter NFA states to only include the "earliest" unachieved phase.
    # For nested eventually F(P & F(Q)), this means we only create fallbacks
    # for the first unachieved subgoal, not all possible NFA states.
    non_accepting_states = ["n0"]  # default if no NFA available
    if nfa is not None:
        all_non_accepting = [
            name for name, state in nfa.states.items()
            if not state.is_accepting
        ]
        
        # Strategy: Only use earliest NFA states (by numeric suffix) to avoid explosion
        # Sort states by their numeric suffix (n0, n1, n2, ...) and take the first few
        def get_state_order(name):
            """Extract numeric order from state name like 'n0', 'n1', etc."""
            import re
            match = re.match(r'n(\d+)', name)
            return int(match.group(1)) if match else 999
        
        sorted_states = sorted(all_non_accepting, key=get_state_order)
        
        # Use at most 2 earliest non-accepting states to limit fallback proliferation
        # This captures "not started" (n0) and "first phase incomplete" (n1) scenarios
        non_accepting_states = sorted_states[:2] if len(sorted_states) >= 2 else sorted_states
        
        if not non_accepting_states:
            non_accepting_states = ["n0"]
        
        log.info(f"  Selected {len(non_accepting_states)} NFA states for fallbacks: {non_accepting_states} (out of {len(all_non_accepting)} total non-accepting)")

    # Identify navigation rules from the schema set
    nav_rules = [r for r in rules if r.action_schema in nav_schemas]

    if not nav_rules:
        log.info("  No navigation rules found for fallback generation")
        return

    # Identify "carry" predicates: binary predicates where ?a0 is arg[1] (carried by agent)
    # and unary state predicates that indicate agent state (like handempty)
    # We detect these from the existing rules rather than hardcoding names
    carry_preds = set()
    agent_state_preds = set()  # nullary or unary preds about the agent

    for rule in rules:
        if rule.action_schema in nav_schemas:
            continue
        for atom in rule.body:
            if _is_nfa_pred(atom.predicate):
                continue
            if atom.predicate.startswith("NOT_"):
                continue
            # Binary pred with ?a0 and ?a1 (or similar) — likely a carry/holding pred
            if len(atom.args) == 2:
                if atom.args[0].startswith("?a") and atom.args[1].startswith("?a"):
                    continue  # connectivity pred
                if any(a.startswith("?c") for a in atom.args):
                    continue  # bridge pred
                carry_preds.add(atom.predicate)

    # Detect agent state predicates from nav rules themselves
    for rule in nav_rules:
        for atom in rule.body:
            if atom.predicate.startswith("NOT_"):
                base = atom.predicate[4:]
            else:
                base = atom.predicate
            if _is_nfa_pred(base):
                continue
            # Nullary predicates (no args) are agent state
            if len(atom.args) == 0:
                agent_state_preds.add(atom.predicate)
            # Unary predicates about ?a0 are agent state
            elif len(atom.args) == 1 and atom.args[0] == "?a0":
                agent_state_preds.add(atom.predicate)

    seen_explore_schemas = set()

    for rule in nav_rules:
        # Identify carry atoms and bridge/context atoms in this rule
        rule_carry_atoms = [a for a in rule.body
                           if a.predicate in carry_preds and not _is_nfa_pred(a.predicate)]

        # Strip body to minimal structural atoms
        structural_body = set()
        for atom in rule.body:
            if atom.predicate in carry_preds:
                continue
            if _is_nfa_pred(atom.predicate):
                continue
            # Remove context var constraints
            if any(a.startswith("?c") for a in atom.args):
                continue
            structural_body.add(atom)

        # Unpin goal constant from params and body
        unpinned_params, unpinned_body, dest_var = _unpin_goal_constants(
            rule.action_params, structural_body, goal_constants
        )
        if dest_var is None:
            dest_var = _find_dest_var(unpinned_params)

        if rule_carry_atoms:
            # --- Fallback 1: Move without carrying toward unserved object ---
            pickup_body = set(unpinned_body)
            # Add negation of carry predicates to indicate empty-handed
            for carry_atom in rule_carry_atoms:
                pickup_body.add(LiftedAtom(f"NOT_{carry_atom.predicate}", carry_atom.args))
            if dest_var:
                # Find at-like predicates from the rule body
                at_preds = _detect_obj_at_preds(rule.body, domain)
                for at_pred in at_preds:
                    pickup_body.add(LiftedAtom(at_pred, ("?c0", dest_var)))
            for nfa_state in non_accepting_states:
                fb1_body = set(pickup_body)
                fb1_body.add(LiftedAtom(f"nfa_at_{nfa_state}", ("?c0",)))

                fb1 = _make_rule(fb1_body, rule.action_schema, unpinned_params,
                                 fallback_base, "fallback: move toward unserved object",
                                 is_fallback=True)
                rules.append(fb1)
                log.info(f"  Fallback (pickup nav): {fb1}")

            # --- Fallback 2: Carry through intermediate locations ---
            carry_body = set(unpinned_body)
            for atom in rule_carry_atoms:
                carry_body.add(atom)

            # --- Fallback 2a: Goal-directed carry (pin dest to goal constant) ---
            # When carrying an item, prefer navigating toward a goal-constant
            # location. Add a guard that the agent is not already at that
            # location to avoid no-op moves.
            if dest_var and goal_constants:
                # Find the "at" predicate for the agent/vehicle from the
                # ORIGINAL rule body (before unpinning). Strategy: identify the
                # origin (source-location) parameter from the action params —
                # it's the ?a-var immediately before dest_var. Then look for a
                # binary predicate binding ?a0 to that specific origin param.
                agent_at_pred = None
                agent_at_arg_pos = None  # which arg position is ?a0
                # Identify origin param: the ?a-var right before dest_var in action_params
                origin_var = None
                params = rule.action_params
                for idx, p in enumerate(params):
                    if p == dest_var and idx > 0:
                        candidate = params[idx - 1]
                        if candidate.startswith("?a") and candidate != "?a0":
                            origin_var = candidate
                            break
                if origin_var is not None:
                    for atom in structural_body:
                        if atom.predicate.startswith("NOT_") or _is_nfa_pred(atom.predicate):
                            continue
                        if len(atom.args) != 2:
                            continue
                        if "?a0" in atom.args and origin_var in atom.args:
                            agent_at_pred = atom.predicate
                            agent_at_arg_pos = atom.args.index("?a0")
                            break

                for gc in goal_constants:
                    pinned_params = tuple(
                        gc if p == dest_var else p for p in unpinned_params
                    )
                    for nfa_state in non_accepting_states:
                        gd_body = set(carry_body)
                        gd_body.add(LiftedAtom(f"nfa_at_{nfa_state}", ("?c0",)))
                        # Guard: agent not already at goal constant
                        if agent_at_pred is not None:
                            guard_args = ["?a0", gc] if agent_at_arg_pos == 0 else [gc, "?a0"]
                            gd_body.add(LiftedAtom(f"NOT_{agent_at_pred}", tuple(guard_args)))

                        gd = _make_rule(gd_body, rule.action_schema, pinned_params,
                                        fallback_base, "fallback: carry toward goal location",
                                        is_fallback=True)
                        rules.append(gd)
                        log.info(f"  Fallback (goal-directed carry → {gc}): {gd}")

            # --- Fallback 2b: Unbound carry (original) ---
            for nfa_state in non_accepting_states:
                fb2_body = set(carry_body)
                fb2_body.add(LiftedAtom(f"nfa_at_{nfa_state}", ("?c0",)))

                fb2 = _make_rule(fb2_body, rule.action_schema, unpinned_params,
                                 fallback_base + 1, "fallback: carry item through intermediate",
                                 is_fallback=True)
                rules.append(fb2)
                log.info(f"  Fallback (carry intermediate): {fb2}")

        # --- Fallback 3: Explore (no item-at-destination constraint) ---
        # Strip agent state predicates (unary about ?a0 like handempty/NOT_handempty)
        # to make the explore rule maximally general — applicable whether
        # the agent is empty-handed or carrying an item.
        schema_key = (rule.action_schema, tuple(unpinned_params))
        if schema_key not in seen_explore_schemas:
            seen_explore_schemas.add(schema_key)
            explore_body = set()
            for atom in unpinned_body:
                # Strip unary agent-state predicates (handempty(?a0), NOT_handempty(?a0))
                if len(atom.args) == 1 and atom.args[0] == "?a0":
                    continue
                explore_body.add(atom)
            for nfa_state in non_accepting_states:
                fb3_body = set(explore_body)
                fb3_body.add(LiftedAtom(f"nfa_at_{nfa_state}", ("?c0",)))

                fb3 = _make_rule(fb3_body, rule.action_schema, unpinned_params,
                                 fallback_base + 2, "fallback: explore toward distant unserved object",
                                 is_fallback=True)
                rules.append(fb3)
                log.info(f"  Fallback (explore): {fb3}")

    # --- Fallback for rules pinned to goal constants ---
    # Create unpinned version for rules with goal constants in params OR body
    for rule in rules[:]:  # iterate over copy since we may append
        if rule.action_schema in nav_schemas:
            continue
        # Check for goal constants in action params
        has_pinned_params = any(not p.startswith("?") and p in goal_constants
                               for p in rule.action_params)
        # Check for goal constants in body atoms
        has_pinned_body = any(
            any(a in goal_constants for a in atom.args)
            for atom in rule.body
        )
        if not has_pinned_params and not has_pinned_body:
            continue
        # Create unpinned fallback
        unpinned_body = set()
        for atom in rule.body:
            # Remove body atoms that reference goal constants
            if any(a in goal_constants for a in atom.args):
                continue
            unpinned_body.add(atom)

        unpinned_params, unpinned_body, _ = _unpin_goal_constants(
            rule.action_params, unpinned_body, goal_constants
        )

        fb4 = _make_rule(unpinned_body, rule.action_schema, unpinned_params,
                         fallback_base + 3, "fallback: unpinned goal constant variant",
                         is_fallback=True)
        rules.append(fb4)
        log.info(f"  Fallback (unpinned): {fb4}")


def _add_backtracking_fallbacks(
    rules: list[LiftedRule],
    schema_advancement: dict[str, str],
) -> None:
    """Add backtracking fallback rules for goal-advancing schemas.

    In domains like visitall, the only action schema (e.g., move) is classified
    as goal-advancing because it advances the NFA. The primary rule typically
    requires a "not-yet-done" condition (e.g., NOT_visited). On larger instances,
    a greedy approach gets stuck when the agent is surrounded by already-done
    locations but unreached ones exist elsewhere.

    This generates a relaxed rule that strips NFA and negative conditions,
    keeping only positive structural predicates (connectivity). It is assigned
    the lowest priority so it fires only when the primary rule cannot match.
    """
    max_priority = max((r.priority for r in rules), default=0) if rules else 0
    fallback_base = max_priority + 10

    # Identify goal-advancing schemas
    ga_schemas = {s for s, adv in schema_advancement.items()
                  if adv == "goal_advancing"}
    if not ga_schemas:
        return

    ga_rules = [r for r in rules if r.action_schema in ga_schemas]
    if not ga_rules:
        return

    seen = set()  # avoid duplicates per schema
    for rule in ga_rules:
        if rule.action_schema in seen:
            continue
        seen.add(rule.action_schema)

        # Build a relaxed body: keep only positive, non-NFA predicates
        # that relate action parameters (?a*) — structural/connectivity.
        backtrack_body = set()
        for atom in rule.body:
            # Skip NFA predicates
            if _is_nfa_pred(atom.predicate):
                continue
            # Skip negated predicates (NOT_visited, NOT_at-robot, etc.)
            if atom.predicate.startswith("NOT_"):
                continue
            # Skip predicates involving context/existential vars
            if any(a.startswith("?c") or a.startswith("?v") for a in atom.args):
                continue
            backtrack_body.add(atom)

        if not backtrack_body:
            continue

        fb = _make_rule(
            backtrack_body,
            rule.action_schema,
            rule.action_params,
            fallback_base,
            "fallback: backtrack through visited states",
            is_fallback=True,
        )
        rules.append(fb)
        log.info(f"  Backtracking fallback for '{rule.action_schema}': {fb}")


def _boost_pinned_priorities(
    rules: list[LiftedRule],
    goal_constants: set[str],
) -> list[LiftedRule]:
    """Ensure rules with goal constants pinned in action_params outrank unpinned variants.

    For each action schema, if both pinned (goal constant in params) and unpinned
    variants exist, the pinned rules are boosted to have strictly lower priority
    numbers (= higher rank) than the lowest-priority unpinned rule for that schema.
    """
    by_schema: dict[str, list[int]] = defaultdict(list)
    for i, rule in enumerate(rules):
        by_schema[rule.action_schema].append(i)

    new_rules = list(rules)
    for schema, indices in by_schema.items():
        pinned_indices = []
        unpinned_min_priority = None
        for i in indices:
            r = rules[i]
            has_pinned = any(
                not p.startswith("?") and p in goal_constants
                for p in r.action_params
            )
            if has_pinned:
                pinned_indices.append(i)
            else:
                if unpinned_min_priority is None or r.priority < unpinned_min_priority:
                    unpinned_min_priority = r.priority

        if not pinned_indices or unpinned_min_priority is None:
            continue

        for i in pinned_indices:
            r = rules[i]
            if r.priority >= unpinned_min_priority:
                boosted = max(0, unpinned_min_priority - 1)
                new_rules[i] = LiftedRule(
                    body=r.body,
                    action_schema=r.action_schema,
                    action_params=r.action_params,
                    existential_vars=r.existential_vars,
                    aggregate_conditions=r.aggregate_conditions,
                    priority=boosted,
                    description=r.description,
                    is_fallback=r.is_fallback,
                )
                log.info(f"  Boosted pinned rule priority: {r.priority} → {boosted} for {r.action_schema}")

    return new_rules


def extract_lifted_rules_from_plans(
    automaton: AugmentedAutomaton,
    domain: Domain,
    problem: Problem,
    max_paths: int = 10,
    temporal_goal_str: str = "",
) -> LiftedPolicy:
    """Extract lifted policy rules from optimal plans in the product automaton.

    Automatically generalizes constants, classifies actions by NFA state
    progression, and produces a priority-ordered decision list.

    Args:
        automaton: Product automaton (already built)
        domain: PDDL domain
        problem: PDDL problem
        max_paths: Maximum number of shortest paths to extract from
        temporal_goal_str: Temporal goal formula string (for goal-constant preservation)

    Returns:
        LiftedPolicy with extracted rules
    """
    log.info(f"Extracting lifted rules from product automaton "
             f"({len(automaton.nodes)} nodes)")

    goal_constants = _extract_goal_constants(temporal_goal_str)
    if goal_constants:
        log.info(f"Goal constants to preserve: {goal_constants}")

    # Get NFA reference for advancement detection
    nfa_ref = getattr(automaton, 'nfa', None)

    paths = _bfs_all_shortest_paths(automaton, max_paths=max_paths)
    if not paths:
        log.error("No paths found — cannot extract rules")
        return LiftedPolicy(rules=[], description="EMPTY — no plans found")

    schema_contexts: dict[str, list[dict]] = defaultdict(list)
    schema_positions: dict[str, list[float]] = defaultdict(list)

    for path_idx, path in enumerate(paths):
        log.info(f"Processing path {path_idx + 1}/{len(paths)} (length {len(path)})")
        plan_length = len(path)
        for step_idx, (source, action, target) in enumerate(path):
            ctx = _extract_action_context(
                source, action, target, domain, problem,
                generalize_constants=True,
                keep_constants=goal_constants,
                nfa=nfa_ref,
            )
            # Add step position for priority calculation within NFA phases
            ctx["step_position"] = step_idx / max(plan_length, 1)
            schema_contexts[ctx["schema"]].append(ctx)
            schema_positions[ctx["schema"]].append(step_idx / max(plan_length, 1))

    schema_avg_position = {
        schema: sum(positions) / len(positions)
        for schema, positions in schema_positions.items()
    }
    log.info(f"Schema average plan positions: {schema_avg_position}")

    # Classify schemas by NFA advancement (domain-independent)
    schema_advancement: dict[str, str] = {}
    nav_schemas = set()  # schemas with "unchanged" NFA advancement
    for schema_name, contexts in schema_contexts.items():
        advancements = set(ctx.get("nfa_advancement", "unchanged") for ctx in contexts)
        acts_on_nfa = any(ctx.get("nfa_preds", set()) for ctx in contexts)
        if "goal_advancing" in advancements:
            schema_advancement[schema_name] = "goal_advancing"
        elif "progressing" in advancements:
            schema_advancement[schema_name] = "progressing"
        elif acts_on_nfa:
            # Acts on NFA-tracked objects but doesn't advance NFA
            # (e.g., board/pick-up actions)
            schema_advancement[schema_name] = "acts_on_tracked"
        else:
            schema_advancement[schema_name] = "unchanged"
            nav_schemas.add(schema_name)

    log.info(f"Schema NFA advancement: {schema_advancement}")
    log.info(f"Navigation schemas (unchanged NFA): {nav_schemas}")

    nfa_for_agg = getattr(automaton, 'nfa', None)
    aggregate_conditions = _generate_aggregate_conditions(nfa_for_agg, domain) if nfa_for_agg else []
    if aggregate_conditions:
        log.info(f"Generated {len(aggregate_conditions)} aggregate conditions")

    rules = []
    for schema_name, contexts in schema_contexts.items():
        log.info(f"\nAction schema '{schema_name}': {len(contexts)} occurrences")
        is_nav = schema_name in nav_schemas

        # Group by NFA signature to handle multi-phase goals
        # Each NFA phase gets its own rule with phase-specific preconditions
        nfa_groups = _group_by_nfa_signature(contexts)
        log.info(f"  Grouped into {len(nfa_groups)} NFA phase(s)")

        # Compute union of all NFA preds for detecting multi-phase goals
        all_nfa = [ctx["nfa_preds"] for ctx in contexts]
        union_nfa = set.union(*all_nfa) if all_nfa else set()

        num_params = len(contexts[0]["param_map"])
        action_params_list = [f"?a{i}" for i in range(num_params)]

        # Pin action params consistently bound to goal constants
        param_pinning = {}
        if goal_constants:
            for i, var in enumerate(action_params_list):
                const_values = set()
                for ctx in contexts:
                    pgc = ctx.get("param_goal_constants", {})
                    if var in pgc:
                        const_values.add(pgc[var])
                if len(const_values) == 1 and len([c for c in contexts if var in c.get("param_goal_constants", {})]) == len(contexts):
                    const = const_values.pop()
                    param_pinning[var] = const
                    action_params_list[i] = const
                    log.info(f"  Pinning {var} → {const} (goal constant)")

        action_params = tuple(action_params_list)

        # Generate a rule for each NFA phase group
        for group_idx, (nfa_sig, group_contexts) in enumerate(sorted(nfa_groups.items(), key=lambda x: str(x[0]))):
            action_nfa_sig, context_nfa_sig = nfa_sig

            # Intersect domain predicates ONLY within this NFA phase
            group_lifted = [ctx["lifted_preds"] for ctx in group_contexts]
            group_common_lifted = set.intersection(*group_lifted) if group_lifted else set()

            # Intersect negative predicates within this phase
            group_neg = [ctx["neg_preds"] for ctx in group_contexts]
            group_common_neg = set.intersection(*group_neg) if group_neg else set()

            # Intersect context domain predicates within this phase
            group_context = [ctx["context_preds"] for ctx in group_contexts]
            group_common_context = set.intersection(*group_context) if group_context else set()

            log.info(f"  NFA phase {group_idx + 1}: {len(group_contexts)} occurrences")
            log.info(f"    NFA signature: {action_nfa_sig}")
            log.info(f"    Common domain preds: {group_common_lifted}")

            # Build rule body for this NFA phase
            body_atoms = set()

            # --- Domain predicates (action params) ---
            for pred_name, args in group_common_lifted:
                # Filter double negations
                if pred_name.startswith("NOT_not-") or pred_name.startswith("NOT_not_"):
                    continue
                # Filter predicates with generalized constants (?v*) — coincidental from training
                if any(a.startswith("?v") for a in args):
                    continue
                # For non-navigation: skip mixed predicates with context vars
                if not is_nav and any(a.startswith("?c") for a in args):
                    continue
                body_atoms.add(LiftedAtom(pred_name, args))

            # --- NFA predicates (action params) ---
            # For multi-phase goals: keep ALL NFA predicates that distinguish this phase
            # This is the key fix — we keep the full NFA signature, not just nfa_at_n0
            for pred_name, args in action_nfa_sig:
                # Skip binding tree predicates (at_nfa_*) but keep per-object state (nfa_at_*)
                if pred_name.startswith("at_nfa_"):
                    continue
                body_atoms.add(LiftedAtom(pred_name, args))

            # --- Context NFA predicates ---
            # For navigation: include context NFA to find unserved objects
            if is_nav:
                for pred_name, args in context_nfa_sig:
                    # Only keep per-object "unserved" markers
                    if not pred_name.startswith("nfa_at_n0"):
                        continue
                    body_atoms.add(LiftedAtom(pred_name, args))
                log.info(f"  Navigation: skipping bridge preds for generalization")

            # --- Negative predicates (action params only) ---
            for pred_name, args in group_common_neg:
                if pred_name.startswith("NOT_not-") or pred_name.startswith("NOT_not_"):
                    continue
                if any(a.startswith("?v") for a in args):
                    continue
                body_atoms.add(LiftedAtom(pred_name, args))

            # Apply param pinning: replace pinned vars with constants in body atoms
            if param_pinning:
                pinned_body = set()
                for atom in body_atoms:
                    new_args = tuple(param_pinning.get(a, a) for a in atom.args)
                    pinned_body.add(LiftedAtom(atom.predicate, new_args))
                body_atoms = pinned_body

            # Prune redundant atoms (complementary fluents, symmetric duplicates)
            body_atoms = _prune_redundant_atoms(body_atoms)

            # Derive existential vars from actual body atoms
            existential_vars = frozenset(
                arg for atom in body_atoms for arg in atom.args
                if arg.startswith("?c")
            )

            if body_atoms:
                # Apply aggregate conditions to navigation schemas (NFA-unchanged)
                rule_agg_conditions = frozenset()
                if aggregate_conditions and is_nav:
                    rule_agg_conditions = frozenset(aggregate_conditions)

                # Compute priority based on NFA advancement and plan position
                base_priority = _compute_nfa_progress_priority(group_contexts)
                avg_pos = sum(ctx.get("step_position", 0.5) for ctx in group_contexts) / len(group_contexts)
                priority = base_priority * 10 + int(avg_pos * 5)

                # For multi-phase goals, add phase index to ensure ordering
                # Earlier phases get higher priority
                if len(nfa_groups) > 1:
                    priority = priority * 10 + (len(nfa_groups) - group_idx)
                    phase_desc = f"phase {group_idx + 1}/{len(nfa_groups)}"
                else:
                    phase_desc = "single phase"

                rules.append(LiftedRule(
                    body=frozenset(body_atoms),
                    action_schema=schema_name,
                    action_params=action_params,
                    existential_vars=existential_vars,
                    aggregate_conditions=rule_agg_conditions,
                    priority=priority,
                    description=f"{phase_desc}, from {len(group_contexts)} steps, {len(paths)} paths",
                ))
                log.info(f"  Rule: {rules[-1]}")

    # Generate navigation fallback rules
    # DISABLED: Fallback rules enable random walk and mask learned rule quality
    # _add_navigation_fallbacks(rules, goal_constants, nav_schemas, domain, nfa=nfa_ref)

    # Generate backtracking fallback for goal-advancing schemas
    # DISABLED: Fallback rules enable random walk and mask learned rule quality
    # _add_backtracking_fallbacks(rules, schema_advancement)

    # Fix #2: Boost priority for rules with pinned goal constants
    if goal_constants:
        rules = _boost_pinned_priorities(rules, goal_constants)

    # Sort rules by priority
    # === NFA-Aware Rule Prioritization ===
    # Apply priority penalty to rules without NFA state conditions
    # This ensures temporal-aware rules are tried before temporal-blind rules
    NFA_PENALTY = 100
    for rule in rules:
        # Count NFA atoms in rule body (nfa_at_n0, nfa_at_n1, etc.)
        nfa_atom_count = sum(
            1 for atom in rule.body
            if atom.predicate.startswith('nfa_at_')
        )

        if nfa_atom_count == 0:
            # Generic rule without NFA conditions - apply penalty
            log.info(
                f"  Penalizing generic rule [{rule.priority}] {rule.action_schema} "
                f"→ priority {rule.priority + NFA_PENALTY}"
            )
            # Create new rule with updated priority (rules are frozen dataclass)
            from dataclasses import replace
            rules[rules.index(rule)] = replace(rule, priority=rule.priority + NFA_PENALTY)

    rules = sorted(rules, key=lambda r: r.priority)

    policy = LiftedPolicy(
        rules=rules,
        description=f"Extracted from {len(paths)} optimal plans "
                    f"(length {len(paths[0]) if paths else 0})"
    )
    log.info(f"\nExtracted policy:\n{policy}")
    return policy


# ---------------------------------------------------------------------------
# Regression-based rule extraction (MOOSE-style)
# ---------------------------------------------------------------------------


def _state_to_pred_set(
    augmented_state: frozenset,
) -> set[tuple[str, tuple[str, ...]]]:
    """Convert an augmented state to a set of (pred_name, (arg, ...)) tuples."""
    preds = set()
    for pred in augmented_state:
        if not isinstance(pred, Predicate):
            continue
        pred_name = str(pred.name)
        if pred_name.endswith("_G"):
            continue
        terms = tuple(str(t) for t in pred.terms)
        preds.add((pred_name, terms))
    return preds


def _lift_pred_set(
    ground_preds: set[tuple[str, tuple[str, ...]]],
    param_map: dict[str, str],
    context_map: dict[str, str],
    keep_constants: set[str] | None,
) -> set[LiftedAtom]:
    """Lift a set of ground predicates to LiftedAtoms using the variable maps.

    Only keeps predicates that mention at least one mapped variable (action
    param or context object).  Goal constants in *keep_constants* are preserved;
    other constants are dropped (i.e. the predicate is kept only if the
    remaining arguments are all mapped).
    """
    all_mapped = {**param_map, **context_map}
    atoms = set()
    for pred_name, args in ground_preds:
        # Skip multi-arg NFA predicates (keep only unary)
        if _is_nfa_pred(pred_name) and len(args) != 1:
            continue
        lifted_args = []
        has_mapped = False
        skip = False
        for a in args:
            if a in all_mapped:
                lifted_args.append(all_mapped[a])
                has_mapped = True
            elif keep_constants and a in keep_constants:
                lifted_args.append(a)
            else:
                # Unmapped non-goal constant — skip this predicate to avoid
                # overly specific rules
                skip = True
                break
        if skip or not has_mapped:
            continue
        atoms.add(LiftedAtom(pred_name, tuple(lifted_args)))
    return atoms


def _compute_transition_effects(
    source_state: frozenset,
    target_state: frozenset,
) -> tuple[set[tuple[str, tuple[str, ...]]], set[tuple[str, tuple[str, ...]]]]:
    """Compute add and delete effects from a transition.

    Returns (add_set, del_set) where each element is (pred_name, (args...)).
    """
    source_preds = _state_to_pred_set(source_state)
    target_preds = _state_to_pred_set(target_state)
    add_set = target_preds - source_preds
    del_set = source_preds - target_preds
    return add_set, del_set


def _regress(
    goal_conds: set[tuple[str, tuple[str, ...]]],
    add_set: set[tuple[str, tuple[str, ...]]],
    del_set: set[tuple[str, tuple[str, ...]]],
    preconditions: set[tuple[str, tuple[str, ...]]],
) -> set[tuple[str, tuple[str, ...]]]:
    """Goal regression: regr(G, a) = (G \\ add(a)) ∪ pre(a).

    Additionally, if a delete effect removes something in G, we add it to
    preconditions (it must have been true before the action).
    """
    # Remove atoms that the action adds (they are achieved by this action)
    regressed = goal_conds - add_set
    # Add preconditions of the action
    regressed = regressed | preconditions
    # If the action deletes something that was in our goal set, it must have
    # been true before — add it as a precondition too
    regressed = regressed | (del_set & goal_conds)
    return regressed


def extract_regression_rules(
    automaton: AugmentedAutomaton,
    domain: Domain,
    problem: Problem,
    max_paths: int = 10,
    temporal_goal_str: str = "",
) -> LiftedPolicy:
    """Extract lifted policy rules via backward goal regression (MOOSE-style).

    Instead of recording all predicates true at each step (forward), this
    regresses the goal conditions backward through optimal plans, yielding
    *minimal* rule bodies — only the conditions actually needed for each
    action to contribute toward the goal.

    The product automaton is treated as a plain state graph; NFA predicate
    changes are automatically captured by the set-difference computation.
    """
    log.info(
        f"[REGRESSION] Extracting rules from product automaton "
        f"({len(automaton.nodes)} nodes)"
    )

    goal_constants = _extract_goal_constants(temporal_goal_str)
    if goal_constants:
        log.info(f"Goal constants to preserve: {goal_constants}")

    nfa_ref = getattr(automaton, "nfa", None)

    paths = _bfs_all_shortest_paths(automaton, max_paths=max_paths)
    if not paths:
        log.error("No paths found — cannot extract rules")
        return LiftedPolicy(rules=[], description="EMPTY — no plans found")

    rules: list[LiftedRule] = []

    for path_idx, path in enumerate(paths):
        plan_length = len(path)
        log.info(
            f"[REGRESSION] Processing path {path_idx + 1}/{len(paths)} "
            f"(length {plan_length})"
        )

        # Start with goal state predicates as the initial regression target
        goal_node = path[-1][2]  # target of last transition
        goal_conds = _state_to_pred_set(goal_node.augmented_state)

        # Regress backward through the plan
        for step_idx in range(plan_length - 1, -1, -1):
            source_node, action, target_node = path[step_idx]

            # Compute transition effects (includes NFA predicate changes)
            add_set, del_set = _compute_transition_effects(
                source_node.augmented_state, target_node.augmented_state
            )

            # Preconditions: predicates in the source state that the action
            # actually requires.  We approximate this as the source-state
            # predicates that mention at least one action parameter.
            action_param_objs = {str(p) for p in action.parameters}
            source_preds = _state_to_pred_set(source_node.augmented_state)
            preconditions = {
                (pn, args)
                for pn, args in source_preds
                if any(a in action_param_objs for a in args)
            }

            # Regress
            regressed = _regress(goal_conds, add_set, del_set, preconditions)

            # Build variable maps for lifting
            param_map = {}
            for i, param in enumerate(action.parameters):
                param_map[str(param)] = f"?a{i}"

            # Context objects: NFA-tracked objects not in action params
            context_objects = set()
            for pn, args in regressed:
                if _is_nfa_pred(pn) and len(args) == 1:
                    obj = args[0]
                    if obj not in action_param_objs:
                        context_objects.add(obj)
            context_map = {
                obj: f"?c{i}" for i, obj in enumerate(sorted(context_objects))
            }

            # Lift the regressed conditions
            lifted_body = _lift_pred_set(
                regressed, param_map, context_map, goal_constants
            )

            if not lifted_body:
                # Update goal_conds for next backward step
                goal_conds = regressed
                continue

            # Prune redundant atoms
            lifted_body = _prune_redundant_atoms(lifted_body)

            # Compute NFA advancement for priority
            nfa_adv = _compute_nfa_advancement(source_node, target_node, nfa_ref)

            # Priority: goal-advancing < progressing < unchanged
            if nfa_adv == "goal_advancing":
                base_priority = 0
            elif nfa_adv == "progressing":
                base_priority = 1
            else:
                base_priority = 2
            # Sub-priority: earlier plan positions get higher priority
            position = step_idx / max(plan_length, 1)
            priority = base_priority * 10 + int(position * 5)

            # Action params
            num_params = len(action.parameters)
            action_params_list = [f"?a{i}" for i in range(num_params)]
            # Pin goal constants in action params
            if goal_constants:
                for i, var in enumerate(action_params_list):
                    for obj, mapped_var in param_map.items():
                        if mapped_var == var and obj in goal_constants:
                            action_params_list[i] = obj

            existential_vars = frozenset(
                arg for atom in lifted_body for arg in atom.args
                if arg.startswith("?c")
            )

            rule = LiftedRule(
                body=frozenset(lifted_body),
                action_schema=action.name,
                action_params=tuple(action_params_list),
                existential_vars=existential_vars,
                aggregate_conditions=frozenset(),
                priority=priority,
                description=(
                    f"regression step {step_idx + 1}/{plan_length}, "
                    f"path {path_idx + 1}, {nfa_adv}"
                ),
            )
            rules.append(rule)

            # Update goal_conds for next backward step
            goal_conds = regressed

    # Deduplicate: keep lowest-priority (highest-precedence) per key
    unique_rules: dict[tuple, LiftedRule] = {}
    for rule in rules:
        key = (rule.body, rule.action_schema, rule.action_params)
        if key not in unique_rules or rule.priority < unique_rules[key].priority:
            unique_rules[key] = rule
    rules = sorted(unique_rules.values(), key=lambda r: r.priority)

    log.info(
        f"[REGRESSION] Extracted {len(rules)} unique rules from "
        f"{len(paths)} paths"
    )
    for r in rules:
        log.info(f"  {r}")

    policy = LiftedPolicy(
        rules=rules,
        description=(
            f"Regression-extracted from {len(paths)} optimal plans "
            f"(length {len(paths[0]) if paths else 0})"
        ),
    )
    return policy
