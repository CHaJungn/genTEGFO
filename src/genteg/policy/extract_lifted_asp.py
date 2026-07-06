"""
Extract lifted policy rules using ASP solver for discrimination.

Instead of intersecting predicates across all plan steps (which requires
ALL occurrences to share a predicate), this approach uses Clingo to find
minimal rule bodies that discriminate good actions from bad actions.

This allows:
- Multiple rules per schema (different conditions for different contexts)
- Predicates that hold for most but not all good actions (if they don't
  also hold for bad actions)
- Explicit handling of negative examples
"""

import logging
import re
import time
from collections import defaultdict
from typing import Optional

from pddl.action import Action
from pddl.core import Domain, Problem
from pddl.logic import Predicate

from ..tracking.automaton import AugmentedAutomaton, AugmentedStateNode
from ..ltl.qprefix import QuantifierType
from .lifted_rule import LiftedAtom, LiftedRule, LiftedPolicy
from .extract_lifted import (
    _extract_goal_constants,
    _bfs_all_shortest_paths,
    _extract_action_context,
    _is_nfa_pred,
)

log = logging.getLogger(__name__)


def _collect_training_examples(
    automaton: AugmentedAutomaton,
    domain: Domain,
    problem: Problem,
    goal_constants: set[str],
    nfa_ref,
) -> list[dict]:
    """Collect all good and bad action examples from the product automaton.

    Returns a list of examples, each with:
    - schema: action schema name
    - good: True if this is an optimal action, False if bad
    - atoms: set of lifted atoms (predicate, args) that hold
    - state_id: identifier for the source state
    """
    examples = []

    # Build map of object -> type for goal predicate injection
    obj_types = {}
    for obj in problem.objects:
        obj_types[str(obj.name)] = list(obj.type_tags)[0] if obj.type_tags else "object"

    # Build adjacency map from domain predicates
    # adjacent(X, Y) means X and Y are adjacent rooms
    adjacency = defaultdict(set)
    for pred in problem.init:
        if isinstance(pred, Predicate) and str(pred.name) == "adjacent":
            args = [str(t) for t in pred.terms]
            if len(args) == 2:
                adjacency[args[0]].add(args[1])

    # Find optimal paths
    paths = _bfs_all_shortest_paths(automaton, max_paths=10)
    if not paths:
        return examples

    # Collect all optimal state-action pairs
    optimal_pairs = set()  # (state_id, action_name, action_params)
    optimal_states = set()  # state_ids on optimal paths

    for path in paths:
        for source, action, target in path:
            state_key = (id(source), action.name, tuple(str(p) for p in action.parameters))
            optimal_pairs.add(state_key)
            optimal_states.add(id(source))

    # For each state on optimal path, collect good and bad actions
    visited_states = set()
    for path in paths:
        for source, action, target in path:
            state_id = id(source)
            if state_id in visited_states:
                continue
            visited_states.add(state_id)

            # Get all grounded actions from this state
            all_actions = list(source.children.keys())

            for act in all_actions:
                # Extract lifted context
                # Find the target node for this action
                target_nodes = source.children.get(act, set())
                if not target_nodes:
                    continue
                target = next(iter(target_nodes))

                ctx = _extract_action_context(
                    source, act, target, domain, problem,
                    generalize_constants=True,
                    keep_constants=goal_constants,
                    nfa=nfa_ref,
                )

                # Determine if good or bad
                act_key = (state_id, act.name, tuple(str(p) for p in act.parameters))
                is_good = act_key in optimal_pairs

                # Build atom set
                atoms = set()
                for pred_name, args in ctx["lifted_preds"]:
                    atoms.add((pred_name, args))
                for pred_name, args in ctx["nfa_preds"]:
                    atoms.add((pred_name, args))
                for pred_name, args in ctx["neg_preds"]:
                    atoms.add((pred_name, args))

                # Inject goal-relational atoms
                # For each action parameter, check if it's the goal or adjacent to goal
                # This enables rules like "move to a room adjacent to goal"
                param_map = ctx["param_map"]  # concrete_obj -> ?a0, ?a1, ...
                for obj, var in param_map.items():
                    if obj in goal_constants:
                        # This parameter IS the goal
                        atoms.add(("is_goal", (var,)))
                    # Check if this parameter is adjacent to any goal constant
                    for goal_const in goal_constants:
                        if goal_const in adjacency.get(obj, set()):
                            atoms.add(("adjacent_to_goal", (var,)))

                examples.append({
                    "schema": ctx["schema"],
                    "good": is_good,
                    "atoms": atoms,
                    "state_id": state_id,
                    "action": act,
                    "param_map": ctx["param_map"],  # Store for parameter count
                })

    return examples


def _generate_asp_program(
    examples: list[dict],
    schema_names: set[str],
) -> tuple[str, dict]:
    """Generate ASP program for lifted rule learning.

    Returns:
        (program_string, atom_to_id_map)
    """
    lines = []

    # Collect all candidate atoms per schema
    schema_atoms = defaultdict(set)  # schema -> set of atoms
    example_atoms = defaultdict(set)  # example_idx -> set of atoms

    for idx, ex in enumerate(examples):
        schema_atoms[ex["schema"]].update(ex["atoms"])
        example_atoms[idx] = ex["atoms"]

    # Assign integer IDs to atoms for compact encoding
    atom_to_id = {}
    id_to_atom = {}
    atom_id = 0
    for schema in schema_names:
        for atom in sorted(schema_atoms[schema]):
            atom_to_id[(schema, atom)] = atom_id
            id_to_atom[atom_id] = (schema, atom)
            atom_id += 1

    # Generate facts
    lines.append("% Schema declarations")
    for s in sorted(schema_names):
        lines.append(f'schema("{s}").')

    lines.append("\n% Candidate atoms per schema")
    for (schema, atom), aid in sorted(atom_to_id.items(), key=lambda x: x[1]):
        pred_name, args = atom
        # Escape for Clingo
        atom_str = f'{pred_name}({",".join(args)})'
        lines.append(f'candidate("{schema}", {aid}).  % {atom_str}')

    lines.append("\n% Examples")
    for idx, ex in enumerate(examples):
        schema = ex["schema"]
        good = ex["good"]
        lines.append(f'example({idx}, "{schema}").')
        if good:
            lines.append(f'good({idx}).')
        else:
            lines.append(f'bad({idx}).')

        # Which atoms hold in this example
        for atom in ex["atoms"]:
            aid = atom_to_id.get((schema, atom))
            if aid is not None:
                lines.append(f'holds({idx}, {aid}).')

    # Generate rules
    # Allow up to 2 rules per schema to handle different contexts
    max_rules_per_schema = 2
    lines.append(f"""
% Maximum rules per schema
#const max_rules={max_rules_per_schema}.

% Rule index per schema
rule(S, R) :- schema(S), R = 0..max_rules-1.

% Decision variable: which atoms are in which rule body?
{{ in_body(S, R, A) }} :- candidate(S, A), rule(S, R).

% Assign each example to exactly one rule (for its schema)
{{ assigned(E, R) }} :- example(E, S), rule(S, R).
:- example(E, S), not #count{{ R : assigned(E, R) }} = 1.

% A rule fires for an example if assigned and all body atoms hold
fires(E) :- assigned(E, R), example(E, S),
            not #count{{ A : in_body(S, R, A), not holds(E, A) }} > 0.

% Constraint: all good examples must fire
:- good(E), not fires(E).

% Constraint: no bad examples may fire
:- bad(E), fires(E).

% Minimize: prefer fewer rules used, then smaller bodies
#minimize {{ 10,S,R : in_body(S, R, _), rule(S, R) }}.
#minimize {{ 1,S,R,A : in_body(S, R, A) }}.

#show in_body/3.
#show assigned/2.
""")

    return "\n".join(lines), id_to_atom


def _solve_asp(program: str, num_threads: int = 8, timeout: int = 60) -> Optional[dict]:
    """Solve the ASP program and return selected atoms.

    Returns:
        Dict mapping (schema, rule_idx) to set of atom_ids, or None if unsolvable
    """
    try:
        import clingo
    except ImportError:
        log.error("Clingo not installed")
        return None

    selected = defaultdict(set)  # (schema, rule_idx) -> set of atom_ids
    solved = [False]  # Use list for mutable closure

    def on_model(model):
        for sym in model.symbols(shown=True):
            if sym.name == "in_body" and len(sym.arguments) == 3:
                schema = str(sym.arguments[0]).strip('"')
                rule_idx = sym.arguments[1].number
                atom_id = sym.arguments[2].number
                selected[(schema, rule_idx)].add(atom_id)

    def on_finish(result):
        solved[0] = True

    ctl = clingo.Control()
    ctl.add("base", [], program)
    ctl.ground([("base", [])])

    # Solve with timeout using solve_async
    handle = ctl.solve(on_model=on_model, on_finish=on_finish, async_=True)

    # Wait for completion or timeout
    import time
    start = time.time()
    while not solved[0] and time.time() - start < timeout:
        handle.wait(0.1)  # Check every 100ms

    if not solved[0]:
        handle.cancel()
        log.warning(f"ASP solving timed out after {timeout}s")
        return None

    if handle.get().satisfiable:
        return selected
    return None


def extract_lifted_rules_asp(
    automaton: AugmentedAutomaton | list[tuple[AugmentedAutomaton, Problem]],
    domain: Domain,
    problem: Problem | None = None,
    temporal_goal_str: str = "",
    num_threads: int = 8,
    timeout: int = 60,
) -> LiftedPolicy:
    """Extract lifted policy rules using ASP discrimination.

    Args:
        automaton: Product automaton (already built), or list of (automaton, problem)
                   tuples for multi-instance training
        domain: PDDL domain
        problem: PDDL problem (required if automaton is single, ignored if list)
        temporal_goal_str: Temporal goal formula (for goal constants)
        num_threads: Number of threads for Clingo
        timeout: Timeout in seconds

    Returns:
        LiftedPolicy with extracted rules
    """
    log.info("Extracting lifted rules via ASP discrimination")
    print("DEBUG: Entering extract_lifted_rules_asp", flush=True)

    goal_constants = _extract_goal_constants(temporal_goal_str)
    print(f"DEBUG: Goal constants: {goal_constants}", flush=True)

    # Handle both single automaton and list of (automaton, problem) tuples
    print(f"DEBUG: automaton type: {type(automaton)}, is list: {isinstance(automaton, list)}", flush=True)
    if isinstance(automaton, list):
        # Multi-instance training
        import time
        all_examples = []
        print(f"DEBUG: Processing {len(automaton)} training instances", flush=True)
        for i, (auto, prob) in enumerate(automaton):
            print(f"DEBUG: Processing instance {i+1}/{len(automaton)}...", flush=True)
            log.info(f"Collecting examples from training instance {i+1}/{len(automaton)}...")
            start = time.time()
            nfa_ref = getattr(auto, 'nfa', None)
            print(f"DEBUG: Calling _collect_training_examples...", flush=True)
            examples = _collect_training_examples(
                auto, domain, prob, goal_constants, nfa_ref
            )
            print(f"DEBUG: Collected {len(examples)} examples", flush=True)
            log.info(f"  Collected {len(examples)} examples in {time.time()-start:.1f}s")
            all_examples.extend(examples)
        examples = all_examples
        log.info(f"Total: {len(examples)} examples from {len(automaton)} training instances")
        print(f"DEBUG: Total examples collected: {len(examples)}", flush=True)
    else:
        # Single instance training (backward compatible)
        if problem is None:
            raise ValueError("problem must be provided when automaton is a single instance")
        nfa_ref = getattr(automaton, 'nfa', None)
        examples = _collect_training_examples(
            automaton, domain, problem, goal_constants, nfa_ref
        )

    print(f"DEBUG: About to check if examples is empty...", flush=True)
    if not examples:
        log.error("No training examples found")
        return LiftedPolicy(rules=[], description="No examples")

    print(f"DEBUG: Counting good/bad...", flush=True)
    # Count good/bad
    print(f"DEBUG: Summing good examples...", flush=True)
    good_count = sum(1 for ex in examples if ex["good"])
    print(f"DEBUG: Good count: {good_count}", flush=True)
    bad_count = len(examples) - good_count
    log.info(f"Collected {len(examples)} examples: {good_count} good, {bad_count} bad")

    print(f"DEBUG: Getting schema names...", flush=True)
    # Get schema names and their parameter counts
    schema_names = set(ex["schema"] for ex in examples)
    print(f"DEBUG: Schema names: {schema_names}", flush=True)
    schema_param_counts = {}
    print(f"DEBUG: Computing schema param counts...", flush=True)
    for i, ex in enumerate(examples):
        schema = ex["schema"]
        if schema not in schema_param_counts:
            print(f"DEBUG: Processing schema {schema} from example {i}...", flush=True)
            # param_map maps concrete objects to ?a0, ?a1, ...
            # Count how many ?a* variables there are
            param_vars = [v for v in ex["param_map"].values() if v.startswith("?a")]
            schema_param_counts[schema] = len(param_vars)
            print(f"DEBUG: Schema {schema} has {len(param_vars)} params", flush=True)
    print(f"DEBUG: Done computing param counts: {schema_param_counts}", flush=True)

    # Generate ASP program
    print(f"DEBUG: About to generate ASP program...", flush=True)
    log.info("Generating ASP program...")
    start = time.time()
    program, id_to_atom = _generate_asp_program(examples, schema_names)
    print(f"DEBUG: ASP program generated, size={len(program)}", flush=True)
    log.info(f"ASP program generated in {time.time()-start:.1f}s ({len(program)} chars)")

    # Debug: print first 2000 chars of program
    print(f"DEBUG: ASP program (first 2000 chars):\n{program[:2000]}", flush=True)

    # Solve
    print(f"DEBUG: Starting ASP solve...", flush=True)
    log.info("Solving ASP program...")
    start = time.time()
    selected = _solve_asp(program, num_threads, timeout)
    print(f"DEBUG: ASP solve completed", flush=True)
    log.info(f"ASP solving took {time.time()-start:.1f}s")

    if selected is None:
        log.error("ASP solver found no solution")
        return LiftedPolicy(rules=[], description="No solution")

    log.info(f"ASP selected rules for {len(selected)} (schema, rule_idx) pairs")

    # Build rules from selected atoms
    rules = []
    for (schema, rule_idx), atom_ids in sorted(selected.items()):
        if not atom_ids:
            continue

        body_atoms = set()
        existential_vars = set()
        for atom_id in atom_ids:
            s, atom = id_to_atom[atom_id]
            if s == schema:
                pred_name, args = atom
                body_atoms.add(LiftedAtom(pred_name, args))
                for arg in args:
                    if arg.startswith("?c"):
                        existential_vars.add(arg)

        if body_atoms:
            # Use the schema's parameter count
            num_params = schema_param_counts.get(schema, 1)
            action_params = tuple(f"?a{i}" for i in range(num_params))

            rule = LiftedRule(
                body=frozenset(body_atoms),
                action_schema=schema,
                action_params=action_params,
                existential_vars=frozenset(existential_vars),
                priority=0,
                description=f"ASP-learned rule",
            )
            rules.append(rule)
            log.info(f"  Rule for {schema}: {rule}")

    return LiftedPolicy(
        rules=rules,
        description=f"ASP-learned from {len(examples)} examples",
    )
