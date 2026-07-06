"""
Execute a lifted policy rule by rule with variable unification.

At each step:
1. Compute the current augmented state (PDDL state + NFA predicates)
2. Try each rule in priority order
3. For the first rule whose body can be satisfied, find a grounding
4. Execute the grounded action, progress NFA tracking
"""

import logging
import random
from collections import defaultdict
from typing import Optional

from pddl.action import Action
from pddl.core import Domain, Problem
from pddl.logic import Predicate, Constant

from .lifted_rule import LiftedAtom, LiftedRule, LiftedPolicy
from ..ltl.nfa import NFA
from ..planning.grounding import ground
from ..planning.state import State, check_formula, apply_action_effects
from ..tracking.hierarchical import (
    BindingNode, HierarchicalTrackingStructure,
    build_binding_tree, progress_binding_tree,
    check_goal_recursive, flatten_binding_tree_to_predicates,
    create_hierarchical_structure, create_per_object_nfa_predicates,
)
from ..ltl.qprefix import QuantifierType

log = logging.getLogger(__name__)


def _state_predicates_index(state: State) -> dict[str, list[tuple[str, ...]]]:
    """Index state predicates by name for fast lookup.

    Returns:
        {pred_name: [(term1, term2, ...), ...]}
    """
    index = defaultdict(list)
    for pred in state:
        if isinstance(pred, Predicate):
            pred_name = str(pred.name)
            terms = tuple(str(t) for t in pred.terms)
            index[pred_name].append(terms)
    return index


def _evaluate_aggregate_condition(
    condition,
    pred_index: dict[str, list[tuple[str, ...]]],
    assignment: dict[str, str],
    domain_objects: set[str],
) -> bool:
    """Evaluate an aggregate condition against the current state.
    
    Args:
        condition: AggregateCondition to evaluate
        pred_index: State predicate index
        assignment: Current variable assignment
        domain_objects: All objects in the domain
        
    Returns:
        True if condition is satisfied
    """
    from .lifted_rule import AggregateCondition
    
    def get_value(value_type: str, pattern: str) -> int:
        """Get numerical value for left/right side of condition."""
        if value_type == "constant":
            return int(pattern)
        elif value_type == "count":
            # Count predicates matching the pattern
            # Pattern like "on(?x, ?y)" or "clear(?x)"
            import re
            
            # Extract predicate name and argument patterns
            match = re.match(r'(\w+)\((.*)\)', pattern)
            if not match:
                return 0
            
            pred_name = match.group(1)
            arg_patterns = [a.strip() for a in match.group(2).split(',')]
            
            # Count matching instances
            count = 0
            for terms in pred_index.get(pred_name, []):
                if len(terms) != len(arg_patterns):
                    continue
                    
                # Check if this instance matches the pattern
                matches = True
                for arg_pattern, term in zip(arg_patterns, terms):
                    if arg_pattern.startswith("?"):
                        # Variable - check if bound in assignment
                        var_name = arg_pattern
                        if var_name in assignment:
                            if assignment[var_name] != term:
                                matches = False
                                break
                        # If variable not bound, it can match any term
                    else:
                        # Constant - must match exactly
                        if arg_pattern != term:
                            matches = False
                            break
                
                if matches:
                    count += 1
            
            return count
        elif value_type == "count_objects":
            # Count total objects of a type
            return len(domain_objects)
        else:
            return 0
    
    left_val = get_value(condition.left_type, condition.left_pattern)
    right_val = get_value(condition.right_type, condition.right_pattern)
    
    # Apply operator
    ops = {
        "<": lambda a, b: a < b,
        ">": lambda a, b: a > b,
        "<=": lambda a, b: a <= b,
        ">=": lambda a, b: a >= b,
        "==": lambda a, b: a == b,
        "!=": lambda a, b: a != b,
    }
    
    return ops.get(condition.operator, lambda a, b: False)(left_val, right_val)


def _find_groundings(
    rule: LiftedRule,
    pred_index: dict[str, list[tuple[str, ...]]],
    domain_objects: set[str] = None,
) -> list[dict[str, str]]:
    """Find all variable groundings that satisfy the rule body and aggregate conditions.
    
    For existential variables, we only require that at least one grounding exists.
    For action parameter variables, we require full groundings.
    
    Uses backtracking search over the body atoms.
    Handles NOT_* atoms as negative conditions (check absence).
    Also evaluates aggregate conditions (count comparisons).

    Args:
        rule: The lifted rule to ground
        pred_index: State predicate index from _state_predicates_index
        domain_objects: All objects in the domain (for aggregate conditions)

    Returns:
        List of variable assignment dicts {var_name: object_name}
    """
    # Split into positive and negative atoms
    positive_atoms = [a for a in rule.body if not a.predicate.startswith("NOT_")]
    negative_atoms = [a for a in rule.body if a.predicate.startswith("NOT_")]
    
    # Separate action variables from existential variables
    action_vars = rule.action_variables
    existential_vars = rule.existential_variables
    
    # Sort positive atoms by selectivity
    positive_atoms.sort(key=lambda a: len(pred_index.get(a.predicate, [])))
    
    results = []
    _backtrack_with_existentials(
        positive_atoms, 0, {}, pred_index, results, 
        action_vars, existential_vars
    )
    
    # Expand unbound action variables: if an action variable only appears in
    # negative atoms, the backtracking over positive atoms won't bind it.
    # Enumerate all possible objects from the state for such variables.
    unbound_action_vars = set()
    for assignment in results:
        for av in action_vars:
            if av not in assignment:
                unbound_action_vars.add(av)
    
    if unbound_action_vars:
        # Collect all objects that appear in any state predicate
        all_objects = set()
        for terms_list in pred_index.values():
            for terms in terms_list:
                for t in terms:
                    all_objects.add(t)
        if domain_objects:
            all_objects |= domain_objects
        
        expanded = []
        for assignment in results:
            missing = [av for av in action_vars if av not in assignment]
            if not missing:
                expanded.append(assignment)
            else:
                # Enumerate all combinations for the missing variables
                import itertools
                candidates_per_var = [sorted(all_objects) for _ in missing]
                for combo in itertools.product(*candidates_per_var):
                    new_assign = dict(assignment)
                    for var, val in zip(missing, combo):
                        new_assign[var] = val
                    expanded.append(new_assign)
        results = expanded
    
    # Filter by negative conditions
    if negative_atoms:
        filtered = []
        for assignment in results:
            ok = True
            for neg_atom in negative_atoms:
                # NOT_boarded(?a1) means boarded(?a1) must NOT be in state
                actual_pred = neg_atom.predicate[4:]  # strip "NOT_"
                ground_terms = tuple(assignment.get(a, a) for a in neg_atom.args)
                # Check if this grounded predicate is present
                if ground_terms in pred_index.get(actual_pred, []):
                    ok = False
                    break
            if ok:
                filtered.append(assignment)
        results = filtered
    
    # Filter by aggregate conditions
    if rule.aggregate_conditions and domain_objects:
        filtered = []
        for assignment in results:
            ok = True
            for cond in rule.aggregate_conditions:
                if not _evaluate_aggregate_condition(cond, pred_index, assignment, domain_objects):
                    ok = False
                    break
            if ok:
                filtered.append(assignment)
        results = filtered
    
    return results


def _backtrack_with_existentials(
    atoms: list[LiftedAtom],
    idx: int,
    assignment: dict[str, str],
    pred_index: dict[str, list[tuple[str, ...]]],
    results: list[dict[str, str]],
    action_vars: set[str],
    existential_vars: set[str],
    max_results: int = 100,
):
    """Backtracking search that handles existential variables.
    
    For action variables: must find consistent groundings
    For existential variables: just need to ensure at least one grounding exists
    """
    if len(results) >= max_results:
        return
    
    if idx == len(atoms):
        # Accept partial groundings — unbound action vars that appear only
        # in negative atoms will be expanded later in _find_groundings.
        # At minimum we need all variables that appear in positive atoms bound.
        results.append(dict(assignment))
        return
    
    atom = atoms[idx]
    candidates = pred_index.get(atom.predicate, [])
    
    for terms in candidates:
        if len(terms) != len(atom.args):
            continue
            
        # Try to unify atom.args with terms under current assignment
        new_bindings = {}
        consistent = True
        for arg, term in zip(atom.args, terms):
            if arg.startswith("?"):
                # Variable
                if arg in assignment:
                    if assignment[arg] != term:
                        consistent = False
                        break
                elif arg in new_bindings:
                    if new_bindings[arg] != term:
                        consistent = False
                        break
                else:
                    new_bindings[arg] = term
            else:
                # Constant — must match exactly
                if arg != term:
                    consistent = False
                    break
                    
        if consistent:
            # Extend assignment and recurse
            for var, val in new_bindings.items():
                assignment[var] = val
            _backtrack_with_existentials(
                atoms, idx + 1, assignment, pred_index, results,
                action_vars, existential_vars, max_results
            )
            # Undo
            for var in new_bindings:
                del assignment[var]


def _ground_action_from_rule(
    rule: LiftedRule,
    assignment: dict[str, str],
    grounded_actions: list[Action],
) -> Optional[Action]:
    """Find the grounded action matching the rule's schema + variable assignment.

    Handles unbound action parameters by matching only the bound ones and
    returning the first compatible grounded action.

    Args:
        rule: The lifted rule
        assignment: Variable grounding {?a0: "p1", ?a1: "f2", ...}
        grounded_actions: All grounded actions for this problem

    Returns:
        The matching Action, or None if not found
    """
    # Build partial target: bound params are fixed, unbound are None
    # Constants (non-variable) in action_params are used directly
    bound_params = []
    for var in rule.action_params:
        if not var.startswith("?"):
            bound_params.append(var)  # Goal constant in action param
        else:
            bound_params.append(assignment.get(var))

    candidates = []
    for action in grounded_actions:
        if action.name != rule.action_schema:
            continue
        action_params = tuple(str(p) for p in action.parameters)
        if len(action_params) != len(bound_params):
            continue
        # Check all bound params match
        match = True
        for bound, actual in zip(bound_params, action_params):
            if bound is not None and bound != actual:
                match = False
                break
        if match:
            candidates.append(action)

    if candidates:
        # Shuffle to avoid deterministic bias on unbound params
        random.shuffle(candidates)
        return candidates[0]
    return None


def execute_lifted_policy(
    domain: Domain,
    problem: Problem,
    policy: LiftedPolicy,
    nfa: NFA,
    config: dict,
    max_steps: int = 200,
) -> tuple[bool, list[str], dict]:
    """Execute a lifted policy on a problem instance.

    Args:
        domain: PDDL domain
        problem: PDDL problem
        policy: Lifted policy (ordered decision list)
        nfa: NFA representing the temporal goal
        config: Configuration dict
        max_steps: Maximum execution steps

    Returns:
        (success, list_of_action_strings, attribution) where attribution is:
            {
                "learned_steps": int,
                "fallback_steps": int,
                "revisit_steps": int,
                "total_steps": int,
                "fallback_ratio": float,   # fallback_steps / total_steps, or 0.0
                "per_step": [               # one entry per executed action
                    {"priority": int, "schema": str, "kind": "learned"|"fallback",
                     "is_revisit": bool},
                    ...
                ],
            }
    """
    log.info(f"Executing lifted policy on {problem.name}")
    log.info(f"Policy:\n{policy}")

    # Determine tracking mode
    use_hierarchical = hasattr(nfa, 'qprefix') and nfa.qprefix and not nfa.qprefix.is_empty()

    # Analyze NFA sinks
    nfa.analyze_sinks()

    # Setup hierarchical structure if needed
    hierarchical_structure = None
    if use_hierarchical:
        hierarchical_structure = create_hierarchical_structure(nfa.qprefix)

    # Ground actions
    grounded_actions = ground(domain, problem)
    log.info(f"Grounded {len(grounded_actions)} actions")

    # Extract goal constants and adjacency map from problem
    goal_constants = set()
    adjacency_map = defaultdict(set)
    
    # Build adjacency map from initial state
    for pred in problem.init:
        if isinstance(pred, Predicate):
            pred_name = str(pred.name)
            args = [str(t) for t in pred.terms]
            if pred_name == "adjacent" and len(args) == 2:
                adjacency_map[args[0]].add(args[1])
                adjacency_map[args[1]].add(args[0])
    
    # If config has temporal_goal_str, extract goal constants
    if "temporal_goal_str" in config:
        from ..policy.extract_lifted import _extract_goal_constants
        goal_constants = _extract_goal_constants(config["temporal_goal_str"])

    # Initialize PDDL state
    pddl_state = frozenset(problem.init)

    # Initialize NFA tracking
    if use_hierarchical:
        # Choose initial NFA state
        chosen_initial_nfa = _choose_initial_nfa_state(nfa, pddl_state)
        binding_tree = build_binding_tree(
            hierarchical_structure, problem, chosen_initial_nfa, level=0, parent_context=None
        )
        binding_tree = progress_binding_tree(
            binding_tree, pddl_state, nfa, hierarchical_structure
        )
        nfa_state_name = None
    else:
        chosen_initial_nfa = _choose_initial_nfa_state(nfa, pddl_state)
        binding_tree = None
        # Progress NFA from initial state based on initial PDDL state
        nfa_state_name = _get_nfa_successor_simple(nfa, chosen_initial_nfa, pddl_state)

    log.info(f"Initial NFA state: {chosen_initial_nfa}")
    log.info(f"Tracking mode: {'hierarchical' if use_hierarchical else 'simple'}")

    actions_taken = []
    per_step_attribution: list[dict] = []
    sorted_rules = policy.sorted_rules()
    
    # Get all domain objects for aggregate conditions
    domain_objects = set(str(obj) for obj in problem.objects)
    if not domain_objects:
        # Fallback: extract from types
        for obj in problem.objects:
            domain_objects.add(str(obj))

    recent_states: list[frozenset] = []  # Track recent PDDL states for cycle breaking
    RECENT_WINDOW = 8  # Avoid revisiting states within this many steps

    # Track recent moves to prevent immediate back-and-forth oscillation
    recent_moves: list[tuple[str, str]] = []  # (from_room, to_room) pairs
    MOVE_OSCILLATION_WINDOW = 2  # Prevent immediate reversal of last N moves

    # Track recent state-action pairs to detect infinite loops
    from collections import deque
    recent_state_actions: deque = deque(maxlen=20)  # Last 20 (state, action) pairs
    CYCLE_DETECTION_THRESHOLD = 5  # Abort if same (state,action) repeats this many times

    for step in range(max_steps):
        # Build augmented state
        augmented_state = _compute_augmented_state(
            pddl_state, binding_tree, nfa, nfa_state_name, use_hierarchical,
            goal_constants, adjacency_map
        )

        # Check goal
        if _check_goal(pddl_state, binding_tree, nfa, nfa_state_name,
                       use_hierarchical, hierarchical_structure, problem):
            log.info(f"Goal reached after {step} steps!")
            return (True, [_action_string(a) for a in actions_taken],
                    _summarize_attribution(per_step_attribution))

        # Index the augmented state for fast lookup
        pred_index = _state_predicates_index(augmented_state)

        if log.isEnabledFor(logging.DEBUG):
            nfa_in_state = {k: v for k, v in pred_index.items()
                          if k.startswith("at_nfa_") or k.startswith("nfa_at_")}
            log.debug(f"Step {step}: NFA preds = {dict(nfa_in_state)}")

        # Try each rule in priority order
        action_found = False
        best_revisit = None  # (rule, action, assignment, succ_state) fallback for cycles
        for rule in sorted_rules:
            groundings = _find_groundings(rule, pred_index, domain_objects)
            if not groundings:
                continue

            # Try each grounding until we find one with a valid action
            random.shuffle(groundings)
            for assignment in groundings:
                action = _ground_action_from_rule(rule, assignment, grounded_actions)
                if action is None:
                    continue

                # Check precondition
                if not check_formula(pddl_state, action.precondition):
                    continue

                # Extract action parameters for oscillation check
                action_name = _action_string(action).split('(')[0]
                action_params = [str(p) for p in action.parameters]
                is_move = (action_name == 'move')

                # Apply action
                successors = apply_action_effects(pddl_state, action)
                if not successors:
                    continue

                succ_pddl_state = next(iter(successors))  # Deterministic assumption

                # Skip idempotent actions (no state change)
                if succ_pddl_state == pddl_state:
                    log.debug(f"Step {step}: Skipping {_action_string(action)} "
                             f"(no state change)")
                    continue

                # TEMPORARILY DISABLED: Oscillation prevention was too aggressive
                # Check for move oscillation: prevent immediate reversal of recent moves
                # if is_move and len(recent_moves) >= MOVE_OSCILLATION_WINDOW:
                #     # Extract from/to rooms from move action parameters
                #     # move(robot, door, from_room, to_room)
                #     if len(action_params) >= 4:
                #         current_from = action_params[2]
                #         current_to = action_params[3]
                #         # Check if this reverses the most recent move
                #         last_move = recent_moves[-1]
                #         if last_move == (current_to, current_from):
                #             log.debug(f"Step {step}: Skipping {_action_string(action)} "
                #                      f"(oscillation: reverses {last_move})")
                #             continue

                # Prefer non-recent states to break cycles; save revisit as fallback
                if succ_pddl_state in recent_states:
                    if best_revisit is None:
                        best_revisit = (rule, action, assignment, succ_pddl_state)
                    continue

                # Cycle detection: check if this (state, action) pair has been seen too many times
                state_action_pair = (pddl_state, _action_string(action))
                cycle_count = recent_state_actions.count(state_action_pair)
                if cycle_count >= CYCLE_DETECTION_THRESHOLD:
                    log.warning(f"Step {step}: Detected infinite loop! "
                               f"Action {_action_string(action)} repeated {cycle_count} times "
                               f"from the same state")
                    log.warning(f"  Recent actions: {[sa[1] for sa in list(recent_state_actions)[-10:]]}")
                    return (False, [_action_string(a) for a in actions_taken],
                            _summarize_attribution(per_step_attribution))

                # Progress NFA tracking
                if use_hierarchical:
                    succ_binding_tree = progress_binding_tree(
                        binding_tree, succ_pddl_state, nfa, hierarchical_structure
                    )
                    succ_nfa_state = None
                else:
                    succ_binding_tree = None
                    succ_nfa_state = _get_nfa_successor_simple(
                        nfa, nfa_state_name, succ_pddl_state
                    )

                log.info(f"Step {step}: Rule [{rule.priority}] {rule.action_schema} "
                        f"→ {_action_string(action)}  (grounding: {assignment})")

                # Record this state-action pair for cycle detection
                recent_state_actions.append(state_action_pair)

                # Update state
                recent_states.append(pddl_state)
                if len(recent_states) > RECENT_WINDOW:
                    recent_states.pop(0)
                
                # TEMPORARILY DISABLED: Oscillation prevention was too aggressive
                # Track move for oscillation prevention
                # if is_move and len(action_params) >= 4:
                #     recent_moves.append((action_params[2], action_params[3]))
                #     if len(recent_moves) > MOVE_OSCILLATION_WINDOW:
                #         recent_moves.pop(0)
                
                pddl_state = succ_pddl_state
                binding_tree = succ_binding_tree
                nfa_state_name = succ_nfa_state
                actions_taken.append(action)
                per_step_attribution.append({
                    "priority": rule.priority,
                    "schema": rule.action_schema,
                    "kind": "fallback" if rule.is_fallback else "learned",
                    "is_revisit": False,
                })
                action_found = True
                break

            if action_found:
                break

        if not action_found and best_revisit is not None:
            # All non-recent options exhausted — allow revisiting a recent state
            rv_rule, rv_action, rv_assign, rv_succ = best_revisit

            # Cycle detection for revisits
            state_action_pair = (pddl_state, _action_string(rv_action))
            cycle_count = recent_state_actions.count(state_action_pair)
            if cycle_count >= CYCLE_DETECTION_THRESHOLD:
                log.warning(f"Step {step}: Detected infinite loop in revisit! "
                           f"Action {_action_string(rv_action)} repeated {cycle_count} times "
                           f"from the same state")
                log.warning(f"  Recent actions: {[sa[1] for sa in list(recent_state_actions)[-10:]]}")
                return (False, [_action_string(a) for a in actions_taken],
                        _summarize_attribution(per_step_attribution))

            if use_hierarchical:
                succ_binding_tree = progress_binding_tree(
                    binding_tree, rv_succ, nfa, hierarchical_structure
                )
                succ_nfa_state = None
            else:
                succ_binding_tree = None
                succ_nfa_state = _get_nfa_successor_simple(
                    nfa, nfa_state_name, rv_succ
                )
            log.info(f"Step {step}: Rule [{rv_rule.priority}] {rv_rule.action_schema} "
                    f"→ {_action_string(rv_action)}  (grounding: {rv_assign}) [revisit]")

            # Record this state-action pair
            recent_state_actions.append(state_action_pair)

            recent_states.append(pddl_state)
            if len(recent_states) > RECENT_WINDOW:
                recent_states.pop(0)
            pddl_state = rv_succ
            binding_tree = succ_binding_tree
            nfa_state_name = succ_nfa_state
            actions_taken.append(rv_action)
            per_step_attribution.append({
                "priority": rv_rule.priority,
                "schema": rv_rule.action_schema,
                "kind": "fallback" if rv_rule.is_fallback else "learned",
                "is_revisit": True,
            })
            action_found = True

        if not action_found:
            log.warning(f"Step {step}: No rule applicable!")
            log.warning(f"  State predicates: {sorted(pred_index.keys())}")
            log.warning(f"  NFA preds: {[(k, v) for k, v in pred_index.items() if 'nfa' in k]}")
            # Detailed debug: show why each rule failed
            log.warning(f"  === Rule Matching Debug ===")
            for rule in policy.rules:
                _debug_rule_match(rule, pred_index)
            return (False, [_action_string(a) for a in actions_taken],
                    _summarize_attribution(per_step_attribution))

    log.warning(f"Reached max steps ({max_steps}) without reaching goal")
    return (False, [_action_string(a) for a in actions_taken],
            _summarize_attribution(per_step_attribution))


def _action_string(action: Action) -> str:
    return f"{action.name}({','.join(str(p) for p in action.parameters)})"


def _summarize_attribution(per_step: list[dict]) -> dict:
    """Aggregate per-step rule-firing records into summary counts."""
    total = len(per_step)
    learned = sum(1 for r in per_step if r["kind"] == "learned")
    fallback = sum(1 for r in per_step if r["kind"] == "fallback")
    revisit = sum(1 for r in per_step if r.get("is_revisit"))
    fallback_ratio = fallback / total if total > 0 else 0.0
    return {
        "learned_steps": learned,
        "fallback_steps": fallback,
        "revisit_steps": revisit,
        "total_steps": total,
        "fallback_ratio": fallback_ratio,
        "per_step": per_step,
    }


def _debug_rule_match(rule: LiftedRule, pred_index: dict[str, list[tuple[str, ...]]]) -> None:
    """Debug why a rule failed to match by showing which atoms have no groundings."""
    log.warning(f"  Rule [{rule.priority}] {rule.action_schema}({', '.join(rule.action_params)}):")
    
    missing_preds = []
    found_preds = []
    
    for atom in rule.body:
        pred_name = atom.predicate
        # Handle NOT_ predicates
        if pred_name.startswith("NOT_"):
            actual_pred = pred_name[4:]
            if actual_pred in pred_index:
                found_preds.append(f"NOT_{actual_pred} (checking absence)")
            else:
                found_preds.append(f"NOT_{actual_pred} (trivially satisfied - pred absent)")
        else:
            if pred_name in pred_index:
                instances = pred_index[pred_name]
                found_preds.append(f"{pred_name}({', '.join(atom.args)}) - {len(instances)} instances in state")
            else:
                missing_preds.append(f"{pred_name}({', '.join(atom.args)}) - MISSING from state")
    
    if missing_preds:
        log.warning(f"    FAILED - Missing predicates:")
        for mp in missing_preds:
            log.warning(f"      - {mp}")
    else:
        log.warning(f"    All predicates present, but no valid grounding found")
        log.warning(f"    Body atoms: {[str(a) for a in rule.body]}")


def _choose_initial_nfa_state(nfa: NFA, pddl_state: State) -> str:
    """Choose one NFA initial state consistent with the PDDL state.
    
    For hierarchical (quantified) formulas, we prefer states with TRUE labels
    since specific fluent conditions may not be satisfied in the initial state
    (the bindings haven't been established yet).
    
    For non-quantified formulas, we prefer states whose labels are actually
    satisfied in the current PDDL state.
    """
    from ..ltl.parser import FormulaType, Formula
    
    def is_trivial_label(labels):
        """Check if labels are just TRUE or empty."""
        if not labels:
            return True
        for label in labels:
            if isinstance(label, Formula):
                if label.type == FormulaType.TRUE:
                    continue
                return False
            elif str(label).lower() == "true":
                continue
            else:
                return False
        return True
    
    def has_false_label(labels):
        """Check if labels contain FALSE."""
        for label in labels:
            if isinstance(label, Formula):
                if label.type == FormulaType.FALSE:
                    return True
            elif str(label).lower() == "false":
                return True
        return False

    # Separate states into trivial (TRUE labels) and non-trivial (fluent labels)
    trivial_states = []
    non_trivial_states = []
    
    for state_name in nfa.initial_states:
        nfa_state = nfa.states[state_name]
        
        # Skip states with FALSE labels
        if has_false_label(nfa_state.labels):
            continue
            
        if is_trivial_label(nfa_state.labels):
            trivial_states.append(nfa_state)
        else:
            non_trivial_states.append(nfa_state)

    # For hierarchical (quantified) mode, prefer trivial states since we don't
    # have bindings yet and can't evaluate fluent conditions properly.
    # For simple mode, prefer non-trivial states if their conditions are met.
    # 
    # Since this function is called before we know if we're in hierarchical mode,
    # we prefer TRIVIAL states to be safe - the progress function will properly
    # handle transitions to non-trivial states when the conditions are met.
    if trivial_states:
        chosen = sorted(trivial_states, key=lambda s: s.name)[0]
    elif non_trivial_states:
        chosen = sorted(non_trivial_states, key=lambda s: s.name)[0]
    else:
        raise ValueError("No NFA initial states consistent with the PDDL initial state")
    
    return chosen.name


def _compute_augmented_state(
    pddl_state: State,
    binding_tree: Optional[list[BindingNode]],
    nfa: NFA,
    nfa_state_name: Optional[str],
    use_hierarchical: bool,
    goal_constants: set[str] = None,
    adjacency_map: dict[str, set[str]] = None,
) -> State:
    """Compute augmented state (PDDL + NFA predicates + goal-relational predicates)."""
    # Start with basic augmented state
    if use_hierarchical and binding_tree:
        nfa_predicates = flatten_binding_tree_to_predicates(binding_tree)
        per_object_predicates = create_per_object_nfa_predicates(binding_tree, nfa=nfa)
        augmented = frozenset(pddl_state | set(nfa_predicates) | set(per_object_predicates))
    elif nfa_state_name:
        nfa_predicate = Predicate(f"at_nfa_{nfa_state_name}")
        augmented = frozenset(pddl_state | {nfa_predicate})
    else:
        augmented = pddl_state

    # Inject goal-relational predicates if provided
    if goal_constants and adjacency_map:
        goal_atoms = set()
        for pred in pddl_state:
            if isinstance(pred, Predicate):
                pred_name = str(pred.name)
                if pred_name in ["at", "at-obj"]:  # Location predicates
                    args = [str(t) for t in pred.terms]
                    if len(args) >= 2:  # at(robot, room) or at-obj(item, room)
                        loc = args[-1]  # Last arg is usually the location
                        if loc in goal_constants:
                            # This object IS at the goal location
                            goal_atoms.add(Predicate("is_goal", Constant(loc)))
                        # Check if this location is adjacent to any goal
                        for goal_const in goal_constants:
                            if goal_const in adjacency_map.get(loc, set()):
                                goal_atoms.add(Predicate("adjacent_to_goal", Constant(loc)))
        augmented = frozenset(augmented | goal_atoms)

    return augmented


def _check_goal(
    pddl_state: State,
    binding_tree: Optional[list[BindingNode]],
    nfa: NFA,
    nfa_state_name: Optional[str],
    use_hierarchical: bool,
    hierarchical_structure: Optional[HierarchicalTrackingStructure],
    problem: Problem,
) -> bool:
    """Check if current state satisfies the temporal goal."""
    if use_hierarchical and binding_tree:
        if hierarchical_structure:
            outermost_q = hierarchical_structure.get_outermost_quantifier()
        else:
            outermost_q = binding_tree[0].quantifier_type if binding_tree else None
        if outermost_q is None:
            return False
        accepting = frozenset(nfa.accepting_states)
        temporal_ok = check_goal_recursive(binding_tree, accepting, outermost_q)
        structural_ok = not problem.goal or check_formula(pddl_state, problem.goal)
        return temporal_ok and structural_ok
    else:
        if problem.goal and check_formula(pddl_state, problem.goal):
            return nfa.is_accepting_state(nfa_state_name)
        return False


def _get_nfa_successor_simple(nfa: NFA, current_state: str, pddl_state: State) -> str:
    """Get best NFA successor state for simple (non-quantified) mode."""
    from ..tracking.hierarchical import _check_state_labels

    for transition in nfa.transitions:
        if transition.from_state != current_state:
            continue
        target = nfa.states[transition.to_state]
        if transition.to_state != current_state and _check_state_labels(target, pddl_state, {}):
            return transition.to_state

    # Stay in current state if no progress possible
    return current_state


def compute_optimal_plan_length(
    domain: Domain,
    problem: Problem,
    nfa: NFA,
    state_cap: int = 5000,
    step_cap: int = 200,
) -> Optional[int]:
    """BFS over the product (PDDL × NFA-tracking) space, return shortest plan length.

    Uses on-the-fly product expansion (same machinery as execute_lifted_policy)
    so the full product automaton never has to be materialized. If the BFS
    exceeds state_cap or step_cap before finding a goal, returns None — the
    caller should treat the length-ratio metric as "not available" for that
    instance.

    Args:
        domain: PDDL domain
        problem: PDDL problem
        nfa: NFA representing the temporal goal
        state_cap: Maximum number of distinct product states to enqueue
        step_cap: Maximum BFS depth to explore

    Returns:
        Optimal plan length (number of actions), or None if goal not reached
        within the caps, or 0 if the initial state is already a goal.
    """
    from collections import deque
    from ..tracking.hierarchical import serialize_binding_tree

    use_hierarchical = (hasattr(nfa, "qprefix") and nfa.qprefix
                        and not nfa.qprefix.is_empty())
    nfa.analyze_sinks()

    hierarchical_structure = None
    if use_hierarchical:
        hierarchical_structure = create_hierarchical_structure(nfa.qprefix)

    grounded_actions = ground(domain, problem)

    initial_pddl = frozenset(problem.init)
    chosen_initial_nfa = _choose_initial_nfa_state(nfa, initial_pddl)
    if use_hierarchical:
        binding_tree = build_binding_tree(
            hierarchical_structure, problem, chosen_initial_nfa,
            level=0, parent_context=None,
        )
        binding_tree = progress_binding_tree(
            binding_tree, initial_pddl, nfa, hierarchical_structure
        )
        nfa_state_name = None
        init_track_key = serialize_binding_tree(binding_tree)
    else:
        binding_tree = None
        nfa_state_name = _get_nfa_successor_simple(nfa, chosen_initial_nfa, initial_pddl)
        init_track_key = nfa_state_name

    if _check_goal(initial_pddl, binding_tree, nfa, nfa_state_name,
                   use_hierarchical, hierarchical_structure, problem):
        return 0

    visited: set[tuple] = {(initial_pddl, init_track_key)}
    queue: deque = deque([(initial_pddl, binding_tree, nfa_state_name, 0)])

    while queue:
        if len(visited) > state_cap:
            log.info(f"Optimal-length BFS hit state_cap={state_cap}, giving up")
            return None

        pddl_state, btree, nfa_st, depth = queue.popleft()
        if depth >= step_cap:
            continue

        for action in grounded_actions:
            if not check_formula(pddl_state, action.precondition):
                continue
            successors = apply_action_effects(pddl_state, action)
            if not successors:
                continue
            succ_pddl = next(iter(successors))
            if succ_pddl == pddl_state:
                continue

            if use_hierarchical:
                succ_btree = progress_binding_tree(
                    btree, succ_pddl, nfa, hierarchical_structure
                )
                succ_nfa = None
                succ_track_key = serialize_binding_tree(succ_btree)
            else:
                succ_btree = None
                succ_nfa = _get_nfa_successor_simple(nfa, nfa_st, succ_pddl)
                succ_track_key = succ_nfa

            key = (succ_pddl, succ_track_key)
            if key in visited:
                continue

            if _check_goal(succ_pddl, succ_btree, nfa, succ_nfa,
                           use_hierarchical, hierarchical_structure, problem):
                return depth + 1

            visited.add(key)
            queue.append((succ_pddl, succ_btree, succ_nfa, depth + 1))

    log.info(f"Optimal-length BFS exhausted without finding goal "
             f"({len(visited)} states explored)")
    return None
