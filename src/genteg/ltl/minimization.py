"""
NFA minimization via bisimulation equivalence.

Merges states that are bisimilar (same labels, accepting status, and successors).
"""

import logging
from typing import Dict, FrozenSet, Set, Tuple

from .nfa import NFA, NFAState

log = logging.getLogger('genteg.ltl.minimization')


def compute_state_signature(
    state_name: str,
    nfa: NFA,
    transitions: Dict[str, Set[str]]
) -> Tuple[FrozenSet[str], bool, FrozenSet[str]]:
    """
    Compute a signature for a state based on labels, accepting status, and successors.

    Args:
        state_name: Name of the state
        nfa: The NFA
        transitions: Dict mapping state names to sets of successor state names

    Returns:
        Tuple of (labels, is_accepting, successor_names)
    """
    if state_name not in nfa.states:
        raise ValueError(f"State '{state_name}' not found in NFA")
    
    state = nfa.states[state_name]

    # Convert labels to frozenset of strings for hashing
    labels = frozenset(str(f) for f in state.labels)

    # Get successors - filter to only include states that actually exist
    all_successors = transitions.get(state_name, set())
    valid_successors = frozenset(s for s in all_successors if s in nfa.states)

    return (labels, state.is_accepting, valid_successors)


def merge_bisimilar_states(nfa: NFA) -> NFA:
    """
    Merge states that are bisimilar (same labels, accepting status, and successors).

    This performs a single-pass merge of states with identical signatures.
    States with the same labels, accepting status, and successor sets are merged.

    Args:
        nfa: Input NFA

    Returns:
        Minimized NFA with bisimilar states merged
    """
    # Build transition map: state_name -> set of successor state names
    # Only include transitions where both from_state and to_state exist in nfa.states
    transitions: Dict[str, Set[str]] = {}
    for trans in nfa.transitions:
        # Filter out transitions to/from non-existent states
        if trans.from_state not in nfa.states or trans.to_state not in nfa.states:
            log.warning(f"Skipping transition {trans.from_state} -> {trans.to_state}: "
                       f"one or both states do not exist in NFA")
            continue
        if trans.from_state not in transitions:
            transitions[trans.from_state] = set()
        transitions[trans.from_state].add(trans.to_state)

    # Group states by signature (labels, accepting, successors)
    # Only process states that actually exist in nfa.states
    signature_groups: Dict[Tuple, Set[str]] = {}
    for state_name in nfa.states.keys():
        # Double-check state exists (defensive programming)
        if state_name not in nfa.states:
            log.warning(f"Skipping state '{state_name}': not found in nfa.states")
            continue
        sig = compute_state_signature(state_name, nfa, transitions)
        if sig not in signature_groups:
            signature_groups[sig] = set()
        signature_groups[sig].add(state_name)

    # Create mapping from old state names to representative names
    # For each group, choose the lexicographically smallest name as representative
    # Only include states that actually exist in nfa.states
    state_mapping: Dict[str, str] = {}
    for sig, state_group in signature_groups.items():
        # Filter to only valid states
        valid_group = {s for s in state_group if s in nfa.states}
        if not valid_group:
            continue
        representative = sorted(valid_group)[0]
        for state_name in valid_group:
            state_mapping[state_name] = representative

    # Count merged states
    num_merged = len(nfa.states) - len(set(state_mapping.values()))

    if num_merged == 0:
        log.info("No bisimilar states found to merge")
        return nfa

    # Validate state_mapping only contains states that exist
    invalid_in_mapping = {s for s in state_mapping.keys() if s not in nfa.states}
    if invalid_in_mapping:
        log.warning(f"Found invalid states in state_mapping (not in nfa.states): {invalid_in_mapping}")
        # Remove invalid states from mapping
        state_mapping = {k: v for k, v in state_mapping.items() if k in nfa.states}
    
    log.info(f"Merging {num_merged} bisimilar state(s): {len(nfa.states)} -> {len(set(state_mapping.values()))} states")

    # Log which states are being merged
    # Only log merges for states that actually exist in nfa.states
    for sig, state_group in signature_groups.items():
        if len(state_group) > 1:
            # Filter to only include states that actually exist
            valid_states = {s for s in state_group if s in nfa.states}
            invalid_states = state_group - valid_states
            if invalid_states:
                log.warning(f"Found invalid states in signature group {sig}: {invalid_states} (not in nfa.states)")
            if len(valid_states) <= 1:
                # All but one state in this group don't exist - skip logging
                continue
            representative = sorted(valid_states)[0]
            others = sorted(valid_states - {representative})
            labels_str = ', '.join(sig[0]) if sig[0] else '(empty)'
            log.info(f"  Merging {others} into {representative} (labels: {labels_str})")

    # Create new NFA with merged states
    # Filter initial states to only those that exist and are in the mapping
    valid_initial_states = [s for s in nfa.initial_states if s in nfa.states and s in state_mapping]
    if not valid_initial_states:
        raise ValueError("No valid initial states found after minimization")
    new_initial_states = sorted(set(state_mapping[s] for s in valid_initial_states))
    new_nfa = NFA(initial_states=new_initial_states)
    new_nfa.qprefix = nfa.qprefix

    # Add representative states only (avoid duplicates)
    # Only add states that actually exist in the original NFA
    added_states = set()
    for old_name, new_name in state_mapping.items():
        # Validate that old_name exists in nfa.states
        if old_name not in nfa.states:
            log.warning(f"Skipping state '{old_name}' in mapping: not found in nfa.states")
            continue
        if new_name in added_states:
            continue
        added_states.add(new_name)

        old_state = nfa.states[old_name]
        new_state = NFAState(
            name=new_name,
            labels=old_state.labels,
            is_accepting=old_state.is_accepting
        )
        new_nfa.add_state(new_state)

    # Add transitions with updated names (avoid duplicates)
    # Only include transitions where both states exist and are in the mapping
    added_transitions = set()
    for trans in nfa.transitions:
        # Skip transitions involving states that don't exist or weren't in the mapping
        if trans.from_state not in state_mapping or trans.to_state not in state_mapping:
            continue
        
        new_from = state_mapping[trans.from_state]
        new_to = state_mapping[trans.to_state]

        trans_key = (new_from, new_to)
        if trans_key in added_transitions:
            continue
        added_transitions.add(trans_key)

        new_nfa.add_transition(new_from, new_to)

    return new_nfa


def remove_unreachable_states(nfa: NFA) -> NFA:
    """
    Remove states that are not reachable from any initial state.

    Args:
        nfa: Input NFA

    Returns:
        NFA with unreachable states removed
    """
    # BFS from initial states to find all reachable states
    reachable = set(nfa.initial_states)
    queue = list(nfa.initial_states)

    # Build transition map for quick lookup
    # Only include transitions where both states exist
    transitions: Dict[str, Set[str]] = {}
    for trans in nfa.transitions:
        # Filter out transitions to/from non-existent states
        if trans.from_state not in nfa.states or trans.to_state not in nfa.states:
            continue
        if trans.from_state not in transitions:
            transitions[trans.from_state] = set()
        transitions[trans.from_state].add(trans.to_state)

    # BFS
    while queue:
        current = queue.pop(0)
        for successor in transitions.get(current, set()):
            if successor not in reachable:
                reachable.add(successor)
                queue.append(successor)

    num_unreachable = len(nfa.states) - len(reachable)
    if num_unreachable == 0:
        log.debug("No unreachable states found")
        return nfa

    log.info(f"Removing {num_unreachable} unreachable state(s)")

    # Create new NFA with only reachable states
    new_nfa = NFA(initial_states=nfa.initial_states)
    new_nfa.qprefix = nfa.qprefix

    for state_name in reachable:
        state = nfa.states[state_name]
        new_nfa.add_state(state)

    for trans in nfa.transitions:
        # Only include transitions where both states exist and are reachable
        if (trans.from_state in nfa.states and trans.to_state in nfa.states and
            trans.from_state in reachable and trans.to_state in reachable):
            new_nfa.add_transition(trans.from_state, trans.to_state)

    return new_nfa


def minimize_nfa(nfa: NFA) -> NFA:
    """
    Minimize an NFA by merging bisimilar states and removing unreachable states.

    This is a lightweight minimization that:
    1. Merges states with identical labels, accepting status, and successors
    2. Removes unreachable states

    For full bisimulation minimization (iterative refinement), more complex
    algorithms would be needed.

    Args:
        nfa: Input NFA

    Returns:
        Minimized NFA
    """
    original_states = len(nfa.states)
    original_trans = len(nfa.transitions)

    log.info(f"Starting NFA minimization: {original_states} states, {original_trans} transitions")
    log.debug(f"States in NFA before minimization: {sorted(nfa.states.keys())}")
    log.debug(f"Transitions in NFA: {[(t.from_state, t.to_state) for t in nfa.transitions]}")

    # First merge bisimilar states
    nfa = merge_bisimilar_states(nfa)

    # Then remove unreachable states (in case merging created any)
    nfa = remove_unreachable_states(nfa)

    final_states = len(nfa.states)
    final_trans = len(nfa.transitions)

    if final_states < original_states:
        log.info(f"Minimization complete: {original_states} -> {final_states} states, "
                f"{original_trans} -> {final_trans} transitions")
    else:
        log.info("Minimization complete: no changes")

    return nfa
