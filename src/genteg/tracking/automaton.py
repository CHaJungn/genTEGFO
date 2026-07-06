import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from graphviz import Digraph
from pddl.action import Action
from pddl.core import Domain, Problem
from pddl.logic import Constant, Predicate

from genteg.ltl.ltl_to_nfa import ltl_to_nfa
from genteg.planning.problem import load_temporal_problem
from ..ltl.nfa import NFA, NFAState
from ..ltl.parser import Formula, FormulaType
from ..ltl.qprefix import QuantifierType
from ..planning.grounding import ground
from ..planning.state import Alive, State, StateSpaceGraph, StateSpaceNode, apply_action_effects, check_formula
from .hierarchical import (
    BindingNode,
    HierarchicalTrackingStructure,
    build_binding_tree,
    check_goal_recursive,
    create_hierarchical_structure,
    create_per_object_nfa_predicates,
    flatten_binding_tree_to_predicates,
    progress_binding_tree,
    serialize_binding_tree,
)

log = logging.getLogger('genteg.tracking.automaton')

# Legacy type for backward compatibility
type AugmentedState = Tuple[State, str]  # (original_state, nfa_state_name)


class _AugmentedStateSpaceGraph:
    """
    Private helper class for converting product automaton to StateSpaceGraph.
    
    This class wraps the product automaton to provide a StateSpaceGraph-like interface
    for compatibility with existing code that expects StateSpaceGraph objects.
    """
    def __init__(self, product_automaton: 'AugmentedAutomaton', goal_constants: set = None, adjacency: dict = None):
        self.domain = product_automaton.domain
        self.problem = product_automaton.problem
        self.nodes: Dict[State, StateSpaceNode] = {}
        self.goal_constants = goal_constants or set()
        self.adjacency = adjacency or {}

        # Convert AugmentedStateNodes to StateSpaceNodes
        # Note: keys in tuple tracking mode are (state, tracking_key), not (state, nfa_state)
        for key, prod_node in product_automaton.nodes.items():
            # Create a StateSpaceNode with the augmented state
            # Add goal_location predicates if goal_constants are provided
            aug_state = prod_node.augmented_state
            if self.goal_constants:
                aug_state = self._add_goal_location_preds(aug_state)
            state_node = StateSpaceNode(aug_state, prod_node.id)
            state_node.alive = prod_node.alive
            state_node.goal = prod_node.goal
            self.nodes[aug_state] = state_node

        # Add transitions
        for key, prod_node in product_automaton.nodes.items():
            aug_state = prod_node.augmented_state
            if self.goal_constants:
                aug_state = self._add_goal_location_preds(aug_state)
            state_node = self.nodes[aug_state]
            for action, children in prod_node.children.items():
                for child_prod in children:
                    child_aug_state = child_prod.augmented_state
                    if self.goal_constants:
                        child_aug_state = self._add_goal_location_preds(child_aug_state)
                    child_state_node = self.nodes[child_aug_state]
                    state_node.add_child(action, child_state_node)

    def _add_goal_location_preds(self, state: State) -> State:
        """Add goal_location and adjacent_to_goal predicates to a state."""
        from pddl.logic import Constant, Predicate
        extra_preds = set()
        
        for gc in self.goal_constants:
            # Add goal_location(gc)
            extra_preds.add(Predicate("goal_location", Constant(gc)))
            
            # Find objects adjacent to goal and add adjacent_to_goal
            for obj_name, adjacent_objs in self.adjacency.items():
                if gc in adjacent_objs:
                    extra_preds.add(Predicate("adjacent_to_goal", Constant(obj_name)))
        
        return frozenset(state | extra_preds)


def _check_satisfied_bindings_recursive(nodes: List[BindingNode]) -> bool:
    """
    Private helper: Recursively check if any binding node is marked as satisfied.
    
    Traverses the binding tree and returns True if any node has is_satisfied=True.
    
    Args:
        nodes: List of BindingNode at current level
        
    Returns:
        True if any binding is satisfied
    """
    for n in nodes:
        if n.is_satisfied:
            return True
        if n.children:
            if _check_satisfied_bindings_recursive(list(n.children.values())):
                return True
    return False


# TupleTrackingInfo removed - using hierarchical tracking instead

class AugmentedStateNode:
    """
    A node in the augmented automaton with hierarchical tracking support.

    Attributes:
        pddl_state: The PDDL planning state (set of predicates)
        nfa_state_name: Name of NFA state (for simple goals without quantifiers)
        binding_tree: Hierarchical binding tree (for nested quantifiers)
        augmented_state: Planning state augmented with NFA predicates
        id: Unique identifier for this node
        children: Dict mapping actions to successor nodes
        alive: Whether this state can reach a goal
        goal: Whether this is a goal state
        parents: Parent nodes in the product graph
        use_hierarchical_tracking: Whether to use hierarchical binding tree mode
        hierarchical_structure: Hierarchical structure info (for nested quantifiers)
    """

    def __init__(
        self,
        state: State,
        nfa_state_name: Optional[str],
        nfa: NFA,
        node_id: int,
        binding_tree: Optional[List[BindingNode]] = None,
        use_hierarchical_tracking: bool = False,
        hierarchical_structure: Optional[HierarchicalTrackingStructure] = None
    ):
        self.state = state
        self.nfa_state_name = nfa_state_name
        self.nfa = nfa  # Store NFA reference for is_goal() method
        self.id = node_id
        self.binding_tree = binding_tree or []
        self.use_hierarchical_tracking = use_hierarchical_tracking
        self.hierarchical_structure = hierarchical_structure

        # Create augmented state with NFA state predicate(s)
        if self.use_hierarchical_tracking:
            # Hierarchical binding tree mode
            nfa_predicates = flatten_binding_tree_to_predicates(self.binding_tree)
            per_object_predicates = create_per_object_nfa_predicates(self.binding_tree, nfa=nfa)
            self.augmented_state: State = frozenset(state | set(nfa_predicates) | set(per_object_predicates))
        else:
            # Simple mode: single NFA state predicate
            nfa_predicate = Predicate(f"at_nfa_{nfa_state_name}")
            self.augmented_state: State = frozenset(state | {nfa_predicate})

        self.children: Dict[Action, Set['AugmentedStateNode']] = {}
        self.alive = Alive.UNKNOWN
        self.goal = False
        self.parents: Set['AugmentedStateNode'] = set()

    def add_child(self, action: Action, node: 'AugmentedStateNode') -> None:
        """Add a child node reachable via an action."""
        self.children.setdefault(action, set()).add(node)

    def is_goal(self) -> bool:
        """
        Check if this is a goal state using appropriate method based on tracking mode.

        Returns:
            True if this is a goal state
        """
        if self.use_hierarchical_tracking:
            # Use recursive goal checking for nested quantifiers
            return self.is_goal_hierarchical()
        else:
            # Simple mode: externally set goal flag
            return self.goal

    def is_goal_hierarchical(self) -> bool:
        """
        Check goal using hierarchical recursive approach for nested quantifiers.

        This correctly handles formulas like ∀x. ∃y. ◊φ(x,y) by recursively
        checking quantifier semantics at each level.

        Returns:
            True if goal is satisfied according to nested quantifier semantics
        """
        if not self.binding_tree:
            # No bindings to check - fall back to simple goal
            return self.goal

        # Get outermost quantifier from hierarchical structure
        if self.hierarchical_structure:
            outermost_quantifier = self.hierarchical_structure.get_outermost_quantifier()
        else:
            # Fallback: get from first node
            outermost_quantifier = self.binding_tree[0].quantifier_type if self.binding_tree else None

        if outermost_quantifier is None:
            return self.goal

        # Use recursive goal checking algorithm
        accepting_states = frozenset(self.nfa.accepting_states)
        result = check_goal_recursive(
            self.binding_tree,
            accepting_states,
            outermost_quantifier
        )

        log.debug(f"Hierarchical goal check for node_{self.id}: {result}")
        return result

# is_goal_with_tuples removed - using hierarchical tracking instead

    def __str__(self) -> str:
        if self.use_hierarchical_tracking:
            from .hierarchical import count_binding_tree_nodes
            stats = count_binding_tree_nodes(self.binding_tree)
            return f"State({len(self.state)} preds, tree: {stats['leaf_nodes']} leaves, depth {stats['max_depth']})"
        else:
            pred_str = ", ".join(str(p) for p in list(self.state)[:3])
            if len(self.state) > 3:
                pred_str += "..."
            return f"({pred_str}) @ {self.nfa_state_name}"

    def __repr__(self) -> str:
        if self.use_hierarchical_tracking:
            from .hierarchical import count_binding_tree_nodes
            stats = count_binding_tree_nodes(self.binding_tree)
            return f"AugmentedStateNode(id={self.id}, binding_tree: {stats['total_nodes']} nodes, {len(self.state)} preds)"
        else:
            return f"AugmentedStateNode(id={self.id}, nfa={self.nfa_state_name}, states={len(self.state)} preds)"


class AugmentedAutomaton:
    """
    Product automaton combining PDDL state space with NFA.

    Supports two modes:
    1. Simple mode: Single NFA state per state (for non-quantified goals)
    2. Hierarchical tracking mode: Hierarchical binding tree (for quantified FO-LTL goals)

    The product automaton creates states (s, T) where:
    - s is a pddl state (set of predicates)
    - T is a hierarchical binding tree tracking NFA progress for all variable bindings
    """

    def __init__(
        self,
        domain: Domain,
        problem: Problem,
        nfa: NFA,
        hierarchical_structure: Optional[HierarchicalTrackingStructure] = None,
        use_hierarchical_tracking: bool = False,
        max_states: Optional[int] = None
    ):
        """
        Create a product automaton with support for hierarchical nested quantifiers.

        Args:
            domain: PDDL domain
            problem: PDDL problem
            nfa: NFA representing the temporal goal
            hierarchical_structure: Hierarchical structure for nested quantifiers
            use_hierarchical_tracking: Enable hierarchical binding tree mode
            max_states: Maximum number of states to explore (for safety)
        """
        self.domain = domain
        self.problem = problem
        self.nfa = nfa
        self.hierarchical_structure = hierarchical_structure
        self.use_hierarchical_tracking = use_hierarchical_tracking
        self.max_states = max_states

        # Key format depends on mode
        if self.use_hierarchical_tracking:
            # Hierarchical mode: keys are (state, serialized_binding_tree)
            self.nodes: Dict[Tuple[State, FrozenSet], AugmentedStateNode] = {}
        else:
            # Simple mode: keys are (state, nfa_state_name)
            self.nodes: Dict[AugmentedState, AugmentedStateNode] = {}

        self.next_id = 0
        self.initial_node = None  # Track initial node for reachability analysis

        # Determine mode string for logging
        if self.use_hierarchical_tracking:
            if hierarchical_structure:
                mode_str = f"hierarchical tracking ({hierarchical_structure.total_levels} levels)"
            else:
                mode_str = "hierarchical tracking"
        else:
            mode_str = "simple"

        log.info(f"Building product automaton for {problem.name} in {mode_str} mode with NFA ({len(nfa.states)} states)")
        self._build_product()

    def __str__(self) -> str:
        """String representation of the augmented automaton."""
        goal_nodes = [n for n in self.nodes.values() if n.goal]
        lines = [
            f"AugmentedAutomaton for {self.problem.name}",
            f"  States: {len(self.nodes)}",
            f"  Goal states: {len(goal_nodes)}",
            f"  NFA states: {len(self.nfa.states)}",
        ]

        # Add initial state info
        initial_nodes = []
        for init_state in self.nfa.initial_states:
            key = (self.problem.init, init_state)
            if key in self.nodes:
                initial_nodes.append(self.nodes[key])
        
        if initial_nodes:
            lines.append(
                f"  Initial nodes: {', '.join(f'node_{n.id}@{init_state}' for n, init_state in zip(initial_nodes, self.nfa.initial_states))}"
            )
        else:
            lines.append("  Initial nodes: none found")
        
        # Add goal states info
        if goal_nodes:
            lines.append(f"  Goal nodes: {', '.join(f'node_{n.id}' for n in goal_nodes)}")

        return "\n".join(lines)

    def _ground_condition(
        self,
        condition_template: str,
        tuple_bindings: Dict[str, str],
        existential_bindings: Optional[Dict[str, str]] = None
    ) -> str:
        """
        Ground a condition template with variable bindings.

        Args:
            condition_template: Template like "Delivered(P)" or "At(P, L)"
            tuple_bindings: Bindings for universal variables
            existential_bindings: Bindings for existential variables

        Returns:
            Grounded condition like "Delivered(pkg1)" or "At(pkg1, depot)"
        """
        grounded = condition_template
        all_bindings = {**tuple_bindings, **(existential_bindings or {})}

        for var, obj in all_bindings.items():
            grounded = grounded.replace(var, obj)

        return grounded

    def _evaluate_condition(
        self,
        condition: str,
        original_state: State,
        tuple_bindings: Dict[str, str],
        existential_bindings: Optional[Dict[str, str]] = None
    ) -> bool:
        """
        Evaluate whether a condition holds in the original state state.

        Args:
            condition: Condition template (e.g., "Delivered(P)")
            original_state: Current state
            tuple_bindings: Bindings for universal variables
            existential_bindings: Bindings for existential variables

        Returns:
            True if the grounded condition is in the planning state
        """
        if condition.strip().lower() == "true":
            return True

        grounded = self._ground_condition(condition, tuple_bindings, existential_bindings)

        # Handle special case: grounded result could become "True" after substitution
        if grounded.strip().lower() == "true":
            return True

        # Parse the grounded condition to extract predicate name and arguments
        # Format: "predicateName(arg1, arg2, ...)" or "predicateName(arg1)"
        if '(' in grounded and ')' in grounded:
            pred_name = grounded[:grounded.index('(')]
            args_str = grounded[grounded.index('(') + 1:grounded.rindex(')')]
            args = [a.strip() for a in args_str.split(',')] if args_str else []
        else:
            # Propositional predicate without arguments
            pred_name = grounded
            args = []

        # Check if this predicate is in the original state
        # PDDL predicates have format: (predName arg1 arg2 ...)
        for pred in original_state:
            pred_str = str(pred)
            if pred_str.startswith('(') and pred_str.endswith(')'):
                parts = pred_str[1:-1].split()
                state_pred_name = parts[0] if parts else ""
                state_args = parts[1:] if len(parts) > 1 else []

                if (state_pred_name.lower() == pred_name.lower() and
                    len(state_args) == len(args) and
                    all(sa.lower() == a.lower() for sa, a in zip(state_args, args))):
                    return True

        return False

    def _evaluate_nfa_label(
        self,
        label: Optional[str],
        original_state: State,
        tuple_bindings: Dict[str, str],
        existential_bindings: Optional[Dict[str, str]] = None
    ) -> bool:
        """
        Evaluate whether an NFA transition label is satisfied.

        Args:
            label: NFA transition label (conjunction of conditions)
            original_state: Current state
            tuple_bindings: Bindings for universal variables
            existential_bindings: Bindings for existential variables

        Returns:
            True if all conditions in the label are satisfied

        Note:
            If label contains multiple conditions (e.g., "Delivered(P1), Delivered(P2)"),
            all must be satisfied (conjunction).
        """
        if label is None or label == "":
            return True  # Empty label is always satisfied

        # Handle conjunction (split by & or ∧)
        conditions = [c.strip() for c in label.split(',')]

        for condition in conditions:
            if not self._evaluate_condition(condition, original_state, tuple_bindings, existential_bindings):
                return False

        return True

    def _get_enabled_nfa_transitions(
        self,
        current_nfa_state: str,
        original_state: State,
        tuple_bindings: Dict[str, str],
        existential_bindings: Optional[Dict[str, str]] = None
    ) -> Set[str]:
        """
        Get enabled NFA transitions for a tuple in the current state.
        Check if the target state's labels are satisfied in the current state.

        Args:
            current_nfa_state: Current NFA state for this tuple
            original_state: Current state
            tuple_bindings: Bindings for universal variables
            existential_bindings: Bindings for existential variables

        Returns:
            Set of successor NFA state names that are reachable
        """
        successors = set()

        for transition in self.nfa.transitions:
            if transition.from_state != current_nfa_state:
                continue

            # Check if target state's labels are satisfied
            target_state = self.nfa.states[transition.to_state]

            # If target state has no labels, transition is always enabled
            if not target_state.labels:
                successors.add(transition.to_state)
                continue

            # Check if all labels on the target state are satisfied
            all_satisfied = True
            for formula in target_state.labels:
                formula_str = str(formula)
                # Skip True/False literals
                if formula_str.lower() == "true":
                    continue

                if formula_str.lower() == "false":
                    break

                if not self._evaluate_condition(
                    formula_str,
                    original_state,
                    tuple_bindings,
                    existential_bindings
                ):
                    all_satisfied = False
                    break

            if all_satisfied:
                successors.add(transition.to_state)

        return successors

    # Tuple tracking methods removed - using hierarchical tracking instead
    # _powerset_progression_for_tuple removed
    # _update_tuple_tracking removed
    # _is_tuple_satisfied removed
    # _prune_satisfied_tuples removed
    # _prune_impossible_tuples removed
    # _is_tuple_impossible removed
    # _create_tuple_tracking_key removed
    # _create_node_with_tuples removed
    # _get_or_create_node_with_tuples removed
    # _get_or_create_node_with_tuples_pruned removed

    def _choose_initial_nfa_state(self, pddl_state: State) -> str:
        """
        Choose one NFA initial state consistent with the PDDL state.
        Prefer states with non-trivial labels; fall back to trivial if none exist.
        """
        valid_states = []

        # Filter initial nfa states whose labels are satisfied by the PDDL initial state
        for state_name in self.nfa.initial_states:
            nfa_state = self.nfa.states[state_name]
            # Convert the frozenset of formulas to a string label (comma-separated)
            label_str = ','.join(str(f) for f in nfa_state.labels)
            if self._evaluate_nfa_label(label_str, pddl_state, tuple_bindings={}):
                valid_states.append(nfa_state)

        if not valid_states:
            raise ValueError("No NFA initial states consistent with the PDDL initial state")

        # Separate non-trivial from trivial labels
        non_trivial = [
            s for s in valid_states
            if s.labels != frozenset({FormulaType.TRUE})
        ]
        trivial = [
            s for s in valid_states
            if s.labels == frozenset({FormulaType.TRUE})
        ]

        # prefer to start from non-trivial ones
        chosen_state = sorted(non_trivial or trivial, key=lambda s: s.name)[0]

        return chosen_state.name

    # All tuple tracking methods removed - using hierarchical tracking instead

    def _create_node_with_binding_tree(
        self,
        state: State,
        initial_nfa_state: str
    ) -> AugmentedStateNode:
        """Create a new product state node with hierarchical binding tree."""
        # Build binding tree for all quantifier levels
        binding_tree = build_binding_tree(
            self.hierarchical_structure,
            self.problem,
            initial_nfa_state,
            level=0,
            parent_context=None
        )

        node = AugmentedStateNode(
            state,
            None,  # No single NFA state in hierarchical mode
            self.nfa,
            self.next_id,
            binding_tree=binding_tree,
            use_hierarchical_tracking=True,
            hierarchical_structure=self.hierarchical_structure
        )
        self.next_id += 1

        # Create key for node dictionary
        tree_key = serialize_binding_tree(binding_tree)
        self.nodes[(state, tree_key)] = node
        return node

    def _get_or_create_node_with_binding_tree(
        self,
        state: State,
        binding_tree: List[BindingNode],
        queue: list
    ) -> AugmentedStateNode:
        """Get existing node or create a new one with hierarchical binding tree."""
        # Create key for lookup
        tree_key = serialize_binding_tree(binding_tree)
        key = (state, tree_key)

        if key in self.nodes:
            return self.nodes[key]

        # Create new node
        node = AugmentedStateNode(
            state,
            None,  # No single NFA state in hierarchical mode
            self.nfa,
            self.next_id,
            binding_tree=binding_tree,
            use_hierarchical_tracking=True,
            hierarchical_structure=self.hierarchical_structure
        )
        self.next_id += 1
        self.nodes[key] = node
        queue.append(node)
        return node

    def _build_product(self) -> None:
        """Build the augmented automaton using BFS."""

        # Start with initial state and initial NFA state
        initial_state = frozenset(self.problem.init)
        initial_nfa_states = self.nfa.initial_states

        # Analyze Sinks for Pruning
        self.nfa.analyze_sinks()
        log.info(f"NFA Sinks: Universal={len(self.nfa.universal_sinks)}")
        if self.nfa.canonical_universal_sink:
            log.info(f"Canonical Universal Sink: {self.nfa.canonical_universal_sink}")

        if not initial_nfa_states:
            raise ValueError("NFA has no initial states; cannot build product automaton.")

        if self.use_hierarchical_tracking:
            # In hierarchical mode, NFA labels contain variables (e.g., clear(x))
            # that can't be evaluated without per-object bindings. Try the normal
            # check first; if it fails, pick any initial state — progress_binding_tree()
            # will immediately correct per-object NFA states using actual bindings.
            try:
                chosen_initial_nfa_state = self._choose_initial_nfa_state(initial_state)
            except ValueError:
                # Fall back: prefer non-accepting initial states (more likely to be
                # the "working" state in until/eventually formulas)
                non_accepting = [s for s in initial_nfa_states
                                 if not self.nfa.states[s].is_accepting]
                chosen_initial_nfa_state = sorted(non_accepting or list(initial_nfa_states))[0]
                log.info(f"Hierarchical mode: using fallback initial NFA state {chosen_initial_nfa_state}")
        else:
            chosen_initial_nfa_state = self._choose_initial_nfa_state(initial_state)

        if self.use_hierarchical_tracking:
            # Hierarchical binding tree mode
            initial_node = self._create_node_with_binding_tree(initial_state, chosen_initial_nfa_state)

            # Progress the binding tree based on initial state
            progressed_tree = progress_binding_tree(
                initial_node.binding_tree,
                initial_state,
                self.nfa,
                self.hierarchical_structure
            )

            # Recreate node with progressed tree if it changed
            if progressed_tree != initial_node.binding_tree:
                # Remove old node
                old_tree_key = serialize_binding_tree(initial_node.binding_tree)
                del self.nodes[(initial_state, old_tree_key)]

                # Create new node with progressed tree
                initial_node = AugmentedStateNode(
                    initial_state,
                    None,
                    self.nfa,
                    self.next_id - 1,  # Reuse ID
                    binding_tree=progressed_tree,
                    use_hierarchical_tracking=True,
                    hierarchical_structure=self.hierarchical_structure
                )
                new_tree_key = serialize_binding_tree(progressed_tree)
                self.nodes[(initial_state, new_tree_key)] = initial_node
                
        else:
            # Simple mode
            initial_node = self._create_node(initial_state, chosen_initial_nfa_state)

        # Store reference to initial node for reachability analysis
        self.initial_node = initial_node
        log.debug(f"Init with initial node: {initial_node}")
        queue = [initial_node]


        grounded_actions = ground(self.domain, self.problem)
        log.debug(f"Grounded {len(grounded_actions)} actions")

        max_states_hit = False
        while queue:
            # Check against total nodes created, not just explored
            if self.max_states and len(self.nodes) >= self.max_states:
                log.warning(f"Reached max states limit ({self.max_states}), stopping exploration")
                max_states_hit = True
                break

            current_node = queue.pop(0)
            
            # --- DEAD END PRUNING (Forall) ---
            # If we are in hierarchical mode and a FORALL quantifier has ALL branches permanently failed,
            # then this state is a dead end. We can stop exploring from here (it shouldn't be part of a valid plan).
            if self.use_hierarchical_tracking and current_node.binding_tree:
                # Helper to check if a FORALL has all children failed
                def check_forall_failure(nodes):
                    for node in nodes:
                        if node.quantifier_type == QuantifierType.FORALL:
                            # For FORALL, check if ALL children are failed
                            if node.children:
                                if all(child.is_failed for child in node.children.values()):
                                    return True
                            elif node.is_failed:
                                # Leaf FORALL node that is failed
                                return True
                        # Recurse to check nested quantifiers
                        if node.children:
                            if check_forall_failure(node.children.values()):
                                return True
                    return False

                if check_forall_failure(current_node.binding_tree):
                    current_node.alive = Alive.DEAD_END # Or similar status
                    log.debug(f"Pruning dead end node {current_node.id} (Forall branch failed)")
                    continue

            # Mark all explored states as alive (they are reachable from initial state)
            if current_node.alive == Alive.UNKNOWN:
                current_node.alive = Alive.ALIVE

            # Check if this is a goal state
            if self.use_hierarchical_tracking:
                # Hierarchical mode - uses recursive goal checking
                temporal_satisfied = current_node.is_goal_hierarchical()
                structural_satisfied = not self.problem.goal or check_formula(current_node.state, self.problem.goal)

                if temporal_satisfied and structural_satisfied:
                    current_node.goal = True
                    from .hierarchical import count_binding_tree_nodes
                    stats = count_binding_tree_nodes(current_node.binding_tree)
                    log.debug(f"Found goal state: {current_node} (tree: {stats['total_nodes']} nodes)")

            else:
                # Simple mode: check goal + NFA accepting
                if (self.problem.goal and check_formula(current_node.state, self.problem.goal) and
                    self.nfa.is_accepting_state(current_node.nfa_state_name)):
                    current_node.goal = True
                    log.debug(f"Found goal state: {current_node}")

            # Explore all applicable actions
            for action in grounded_actions:
                if not check_formula(current_node.state, action.precondition):
                    continue

                # Apply action to get successor planning states
                successor_states = apply_action_effects(current_node.state, action)

                for succ_state in successor_states:
                    if self.use_hierarchical_tracking:
                        # Hierarchical binding tree mode
                        # Progress the binding tree based on the successor state
                        succ_binding_tree = progress_binding_tree(
                            current_node.binding_tree,
                            succ_state,
                            self.nfa,
                            self.hierarchical_structure
                        )

                        # Check limit before creating new nodes
                        if self.max_states and len(self.nodes) >= self.max_states:
                            continue

                        # Create or get the product state with binding tree
                        succ_node = self._get_or_create_node_with_binding_tree(
                            succ_state,
                            succ_binding_tree,
                            queue
                        )

                        # Add transition
                        current_node.add_child(action, succ_node)
                        succ_node.parents.add(current_node)

                    else:
                        # Simple mode: check NFA transitions
                        nfa_successors = self._get_nfa_successors(
                            current_node.nfa_state_name,
                            succ_state
                        )

                        for succ_nfa_state in nfa_successors:
                            # Check limit before creating new nodes
                            if self.max_states and len(self.nodes) >= self.max_states:
                                continue

                            # Create or get the product state
                            succ_node = self._get_or_create_node(succ_state, succ_nfa_state, queue)

                            # Add transition
                            current_node.add_child(action, succ_node)
                            succ_node.parents.add(current_node)

        # If max_states limit was hit, check goal status for all created nodes
        # that weren't explored during BFS
        if max_states_hit:
            log.info(f"Checking goal status for all {len(self.nodes)} nodes (max_states limit was hit)")
            for node in self.nodes.values():
                # Only check nodes that haven't been marked as goal yet
                if not node.goal:
                    if self.use_hierarchical_tracking:
                        # Hierarchical mode - uses recursive goal checking
                        temporal_satisfied = node.is_goal_hierarchical()
                        structural_satisfied = not self.problem.goal or check_formula(node.state, self.problem.goal)
                        
                        if temporal_satisfied and structural_satisfied:
                            node.goal = True
                            from .hierarchical import count_binding_tree_nodes
                            stats = count_binding_tree_nodes(node.binding_tree)
                            log.debug(f"Found goal state (post-check): {node} (tree: {stats['total_nodes']} nodes)")
                    
                    else:
                        # Simple mode: check goal + NFA accepting
                        if (self.problem.goal and check_formula(node.state, self.problem.goal) and
                            self.nfa.is_accepting_state(node.nfa_state_name)):
                            node.goal = True
                            log.debug(f"Found goal state (post-check): {node}")
            
            goal_count = sum(1 for n in self.nodes.values() if n.goal)
            log.info(f"Post-check complete: {goal_count} goal states found out of {len(self.nodes)} total nodes")

        log.info(f"Product automaton built: {len(self.nodes)} states")

        # Post-processing: Make goal states terminal by removing outgoing transitions
        # This is essential for policy learning with globally/safety constraints
        self._make_goal_states_terminal()

        # doing this will only keep states alive if they can reach a goal
        #self._prune_unreachable_states()

    def _make_goal_states_terminal(self) -> None:
        """
        Remove all outgoing transitions from goal states to make them terminal.

        Only makes states terminal if they're in "ultimate success" - all bindings
        are in the canonical universal sink (unconditionally accepting state).
        This prevents cutting off the graph for states that are only transiently
        satisfying the goal.
        """
        if not self.nfa.canonical_universal_sink:
            log.info("No canonical universal sink; not making any states terminal")
            return

        goal_states = [n for n in self.nodes.values() if n.goal]

        if not goal_states:
            log.info("No goal states to make terminal")
            return

        # Only make states terminal if they're in the ultimate success state
        terminal_candidates = []
        for node in goal_states:
            if self.use_hierarchical_tracking:
                # Check if all bindings are in canonical universal sink (to checking exists a binding in canonical sink)
                # if self._all_bindings_in_sink(node):
                if self._exists_bindings_in_sink(node):
                    terminal_candidates.append(node)
            else:
                # Simple mode: check if in canonical universal sink
                if node.nfa_state_name == self.nfa.canonical_universal_sink:
                    terminal_candidates.append(node)

        if not terminal_candidates:
            log.info(f"No goal states in canonical universal sink ({self.nfa.canonical_universal_sink}); keeping all goals non-terminal")
            return

        transitions_removed = 0
        modified_nodes = []
        for node in terminal_candidates:
            # Determine if this node should be made terminal
            should_be_terminal = False

            if self.use_hierarchical_tracking:
                # In hierarchical mode, if bindings are in the canonical sink,
                # check if the sink has no outgoing transitions
                canonical_sink = self.nfa.canonical_universal_sink
                if canonical_sink:
                    has_outgoing = any(
                        t.to_state != t.from_state
                        for t in self.nfa.transitions
                        if t.from_state == canonical_sink
                    )
                    should_be_terminal = not has_outgoing
            else:
                # Simple mode: check the node's NFA state
                nfa_state_name = node.nfa_state_name
                if nfa_state_name:
                    has_outgoing = any(
                        t.to_state != t.from_state
                        for t in self.nfa.transitions
                        if t.from_state == nfa_state_name
                    )
                    should_be_terminal = not has_outgoing

            # Only clear children if should be terminal
            if should_be_terminal and node.children:
                num_children = sum(len(successors) for successors in node.children.values())
                transitions_removed += num_children
                node.children.clear()  # Remove all outgoing transitions
                modified_nodes.append(node)

        log.info(f"Made {len(modified_nodes)}/{len(goal_states)} goal state(s) terminal (in canonical sink {self.nfa.canonical_universal_sink} with no outgoing NFA transitions), removing {transitions_removed} outgoing transition(s)")

        # Remove nodes that have become unreachable after making goal states terminal
        self._remove_unreachable_nodes()

    def _all_bindings_in_sink(self, node: AugmentedStateNode) -> bool:
        """
        Check if all bindings in the hierarchical tree are in the canonical universal sink.

        Args:
            node: Augmented state node with binding tree

        Returns:
            True if all leaf bindings are in the canonical universal sink
        """
        if not node.binding_tree:
            return False

        canonical_sink = self.nfa.canonical_universal_sink
        if not canonical_sink:
            return False

        def check_all_in_sink(nodes):
            for n in nodes:
                if n.is_leaf():
                    # Check if this leaf's NFA states are all the canonical sink
                    if not (len(n.nfa_states) == 1 and canonical_sink in n.nfa_states):
                        return False
                else:
                    # Recurse to children
                    if n.children and not check_all_in_sink(list(n.children.values())):
                        return False
            return True

        return check_all_in_sink(node.binding_tree)
    
    def _exists_bindings_in_sink(self, node: AugmentedStateNode) -> bool:
        """
        Check if there is a binding in the hierarchical tree are in the canonical universal sink.

        Args:
            node: Augmented state node with binding tree

        Returns:
            True if any leaf bindings are in the canonical universal sink
        """
        if not node.binding_tree:
            return False

        canonical_sink = self.nfa.canonical_universal_sink
        if not canonical_sink:
            return False

        def check_any_in_sink(nodes):
            for n in nodes:
                if n.is_leaf():
                    # Check if this leaf's NFA state is the canonical sink
                    if (len(n.nfa_states) == 1 and canonical_sink in n.nfa_states):
                        return True
                else:
                    # Recurse to children
                    if n.children and check_any_in_sink(list(n.children.values())):
                        return True
            return False

        return check_any_in_sink(node.binding_tree)

    def _remove_unreachable_nodes(self) -> None:
        """
        Remove nodes that are unreachable from any initial state.

        This fixes the graph after _make_goal_states_terminal() clears children
        of goal states, which can leave some nodes disconnected.

        Uses BFS from the initial state to find reachable nodes, then removes
        unreachable ones from self.nodes and updates parent references.
        """
        from collections import deque

        # Use the stored initial node reference
        if not self.initial_node:
            log.warning("No initial node stored; cannot determine reachability")
            return

        # Check if initial node is still in the nodes dictionary
        if self.initial_node not in self.nodes.values():
            log.warning("Initial node was removed from automaton; cannot determine reachability")
            return

        # BFS from the initial node to find reachable set
        reachable = set()
        queue = deque([self.initial_node])
        reachable.add(self.initial_node)

        while queue:
            node = queue.popleft()
            for action_name, successors in node.children.items():
                for succ in successors:
                    if succ not in reachable:
                        reachable.add(succ)
                        queue.append(succ)

        # Find unreachable nodes
        all_nodes = set(self.nodes.values())
        unreachable = all_nodes - reachable

        if not unreachable:
            return  # No disconnected nodes

        log.info(f"Removing {len(unreachable)} unreachable node(s) after making goal states terminal")

        # Remove unreachable nodes from self.nodes
        # Need to find keys corresponding to unreachable nodes
        keys_to_remove = []
        for key, node in self.nodes.items():
            if node in unreachable:
                keys_to_remove.append(key)

        for key in keys_to_remove:
            del self.nodes[key]

        # Update parent references in remaining nodes
        # Remove unreachable nodes from parents sets
        for node in reachable:
            if node.parents:
                node.parents = {p for p in node.parents if p in reachable}

    def _get_nfa_successors(self, current_nfa_state: str, state: State) -> Set[str]:
        """
        Get NFA successor states based on current NFA state and pddl state.

        For state-labelled NFAs, checks if target state's labels are satisfied.
        Handles existential quantifiers in labels by trying all possible bindings.

        Args:
            current_nfa_state: Current NFA state name
            state: Current PDDL state

        Returns:
            Set of successor NFA state names
        """
        successors = set()

        # Check all outgoing transitions
        for transition in self.nfa.transitions:
            if transition.from_state != current_nfa_state:
                continue

            # Get target state and check its labels (state-labelled NFA)
            target_state = self.nfa.states[transition.to_state]

            # If target state has no labels, transition is always enabled
            if not target_state.labels:
                successors.add(transition.to_state)
                continue

            # Check if labels contain variables (existential quantifiers)
            # First, get the set of actually quantified variables (not just any variables)
            quantified_variables = set()
            if hasattr(self.nfa, 'qprefix') and self.nfa.qprefix and not self.nfa.qprefix.is_empty():
                quantified_variables = {q.variable for q in self.nfa.qprefix.quantifiers}

            variables_in_labels = set()
            for formula in target_state.labels:
                if hasattr(formula, 'variables') and formula.variables:
                    # Only consider variables that are actually quantified
                    # If a variable is not in quantified_variables, it's a constant
                    for var in formula.variables:
                        if var in quantified_variables:
                            variables_in_labels.add(var)

            # If there are QUANTIFIED variables, check if EXISTS a binding that satisfies all labels
            if variables_in_labels:
                # Try all possible bindings of variables to objects
                # Get all objects from domain and problem
                all_objects = self.domain.constants | self.problem.objects
                object_names = [obj.name for obj in all_objects]

                # For nested existentials, we need to try ALL COMBINATIONS of variable assignments
                # For n variables and m objects, this is O(m^n)
                import itertools
                variables_list = sorted(variables_in_labels)  # Consistent ordering
                found_satisfying_binding = False

                # Generate all possible combinations of object assignments for variables
                for combination in itertools.product(object_names, repeat=len(variables_list)):
                    # Create binding mapping each variable to its assigned object
                    binding = dict(zip(variables_list, combination))

                    # Check if all labels are satisfied with this binding
                    all_labels_satisfied = True
                    for formula in target_state.labels:
                        formula_str = str(formula)

                        if formula_str.lower() == "true":
                            continue
                        if formula_str.lower() == "false":
                            all_labels_satisfied = False
                            break

                        # Evaluate with the binding
                        if not self._evaluate_nfa_label(formula_str, state, binding):
                            all_labels_satisfied = False
                            break

                    if all_labels_satisfied:
                        found_satisfying_binding = True
                        break

                if found_satisfying_binding:
                    successors.add(transition.to_state)
            else:
                # No variables - use original logic
                all_satisfied = True
                for formula in target_state.labels:
                    formula_str = str(formula)

                    # Skip True/False literals
                    if formula_str.lower() == "true":
                        continue
                    if formula_str.lower() == "false":
                        all_satisfied = False
                        break

                    # Check if this label is satisfied in the current state
                    if not self._transition_enabled(formula_str, state):
                        all_satisfied = False
                        break

                if all_satisfied:
                    successors.add(transition.to_state)

        # If no enabled successors, stay in current state
        if not successors:
            successors.add(current_nfa_state)

        return successors

    def _transition_enabled(self, label: Optional[str], state: State) -> bool:
        """
        Check if an NFA transition is enabled in the given state.

        This is used for simple mode (unquantified goals) where we don't have
        variable bindings. For quantified goals, use _get_enabled_nfa_transitions instead.

        Args:
            label: Transition label (formula to check)
            state: Current pddl state

        Returns:
            True if the transition can be taken
        """
        # For simple mode (no quantifiers), evaluate label without variable bindings
        return self._evaluate_nfa_label(label, state, {}, {})

    def _create_node(self, state: State, nfa_state_name: str) -> AugmentedStateNode:
        """Create a new product state node (simple mode)."""
        node = AugmentedStateNode(state, nfa_state_name, self.nfa, self.next_id)
        self.next_id += 1
        self.nodes[(state, nfa_state_name)] = node
        return node

    def _get_or_create_node(
        self,
        state: State,
        nfa_state_name: str,
        queue: list
    ) -> AugmentedStateNode:
        """Get existing node or create a new one and add to queue (simple mode)."""
        key = (state, nfa_state_name)
        if key in self.nodes:
            return self.nodes[key]

        node = self._create_node(state, nfa_state_name)
        queue.append(node)
        return node

    # Tuple tracking node creation methods removed - using hierarchical tracking instead

    def get_augmented_states(self) -> Set[State]:
        """
        Get all augmented states (pddl states + NFA predicates).

        Returns:
            Set of augmented states for use in feature generation
        """
        return {node.augmented_state for node in self.nodes.values()}

    def to_state_space_graph(self, problem_name: Optional[str] = None, goal_constants: set = None, adjacency: dict = None) -> StateSpaceGraph:
        """
        Convert the product automaton to a StateSpaceGraph for compatibility
        Args:
            problem_name: Optional name for the problem
            goal_constants: Set of goal constant names to add goal_location predicates
            adjacency: Dict mapping object names to adjacent objects

        Returns:
            A StateSpaceGraph-like object
        """
        return _AugmentedStateSpaceGraph(self, goal_constants=goal_constants, adjacency=adjacency)

    def _create_hierarchical_label(self, node: 'AugmentedStateNode') -> str:
        """
        Create a label for hierarchical tracking mode showing the binding tree structure.

        Args:
            node: Augmented state node with binding tree

        Returns:
            Label string for Graphviz (plain text, properly escaped)
        """
        from .hierarchical import count_binding_tree_nodes

        label_parts = [f"Node {node.id}"]

        if node.binding_tree:
            # Get tree statistics
            stats = count_binding_tree_nodes(node.binding_tree)
            label_parts.append(f"Tree: {stats['total_nodes']} nodes, {stats['leaf_nodes']} leaves")

            # Show summary of binding tree structure
            label_parts.append("-" * 20)

            # Collect leaf bindings and their NFA states
            leaf_info = self._collect_leaf_bindings(node.binding_tree)

            if leaf_info:
                # Group by NFA states for compact display
                state_groups = {}
                for binding_str, nfa_states, is_satisfied, is_witness in leaf_info:
                    state_key = tuple(sorted(nfa_states))
                    if state_key not in state_groups:
                        state_groups[state_key] = []

                    # Mark satisfied and witnesses
                    marker = ""
                    if is_satisfied:
                        marker = " [SAT]"
                    elif is_witness:
                        marker = " [WIT]"

                    state_groups[state_key].append(binding_str + marker)

                # Display grouped bindings
                for state_key, bindings in sorted(state_groups.items()):
                    states_str = ",".join(state_key)
                    label_parts.append(f"@{{{states_str}}}:")

                    # Limit displayed bindings to avoid huge labels
                    max_display = 3
                    for binding in bindings[:max_display]:
                        label_parts.append(f"  {binding}")

                    if len(bindings) > max_display:
                        label_parts.append(f"  ... +{len(bindings) - max_display} more")
            else:
                label_parts.append("(empty tree)")
        else:
            label_parts.append("(no binding tree)")

        # Add goal marker
        if node.goal:
            label_parts.append("-" * 20)
            label_parts.append("*** GOAL ***")

        return "\\n".join(label_parts)

    def _create_hierarchical_predicate_label(self, node: 'AugmentedStateNode') -> str:
        """
        Create a label for hierarchical tracking mode showing predicates instead of binding structure.

        Args:
            node: Augmented state node with binding tree

        Returns:
            Label string for Graphviz showing predicates (plain text, properly escaped)
        """
        from .hierarchical import count_binding_tree_nodes

        label_parts = [f"Node {node.id}"]

        if node.binding_tree:
            # Get tree statistics
            stats = count_binding_tree_nodes(node.binding_tree)
            label_parts.append(f"Tree: {stats['total_nodes']} nodes, {stats['leaf_nodes']} leaves")
            label_parts.append("-" * 20)

            # Extract NFA predicates from augmented state
            # These are predicates like at_nfa_q0(x, y) created from the binding tree
            nfa_predicates = []
            pddl_predicates = []
            
            for pred in node.augmented_state:
                # Handle PDDL Predicate objects - they stringify in format (name arg1 arg2 ...)
                if hasattr(pred, 'name'):
                    # PDDL Predicate object
                    pred_name = pred.name
                    if pred.terms:
                        args_str = ', '.join(str(term) for term in pred.terms)
                        pred_str = f"{pred_name}({args_str})"
                    else:
                        pred_str = pred_name
                else:
                    # Already a string - parse PDDL format: (name arg1 arg2 ...)
                    pred_str = str(pred)
                    if pred_str.startswith('(') and pred_str.endswith(')'):
                        parts = pred_str[1:-1].split()
                        pred_name = parts[0] if parts else ""
                        if len(parts) > 1:
                            args_str = ', '.join(parts[1:])
                            pred_str = f"{pred_name}({args_str})"
                        else:
                            pred_str = pred_name
                    else:
                        # Plain predicate name
                        pred_name = pred_str
                
                # Check if this is an NFA predicate (starts with at_nfa_)
                if pred_name.startswith('at_nfa_'):
                    nfa_predicates.append(pred_str)
                else:
                    pddl_predicates.append(pred_str)

            # Show PDDL state predicates
            if pddl_predicates:
                label_parts.append("PDDL State:")
                # Limit displayed predicates to avoid huge labels
                max_display = 5
                for pred in sorted(pddl_predicates)[:max_display]:
                    label_parts.append(f"  {pred}")
                if len(pddl_predicates) > max_display:
                    label_parts.append(f"  ... +{len(pddl_predicates) - max_display} more")

            # Show NFA predicates (grouped by NFA state for clarity)
            if nfa_predicates:
                label_parts.append("-" * 20)
                label_parts.append("NFA Predicates:")
                
                # Group predicates by NFA state name
                nfa_state_groups = {}
                for pred_str in nfa_predicates:
                    # Extract NFA state name from predicate like "at_nfa_q0(x, y)"
                    # Format: at_nfa_<state_name>(args...)
                    if '(' in pred_str:
                        pred_name = pred_str[:pred_str.index('(')]
                        nfa_state = pred_name.replace('at_nfa_', '')
                        args = pred_str[pred_str.index('('):]
                        if nfa_state not in nfa_state_groups:
                            nfa_state_groups[nfa_state] = []
                        nfa_state_groups[nfa_state].append(args)
                    else:
                        # Propositional predicate
                        pred_name = pred_str
                        nfa_state = pred_name.replace('at_nfa_', '')
                        if nfa_state not in nfa_state_groups:
                            nfa_state_groups[nfa_state] = []
                        nfa_state_groups[nfa_state].append('()')

                # Display grouped by NFA state
                max_states_display = 5
                max_preds_per_state = 3
                for nfa_state in sorted(nfa_state_groups.keys())[:max_states_display]:
                    args_list = nfa_state_groups[nfa_state]
                    label_parts.append(f"  @{nfa_state}:")
                    for args in args_list[:max_preds_per_state]:
                        label_parts.append(f"    at_nfa_{nfa_state}{args}")
                    if len(args_list) > max_preds_per_state:
                        label_parts.append(f"    ... +{len(args_list) - max_preds_per_state} more")
                
                if len(nfa_state_groups) > max_states_display:
                    remaining = len(nfa_state_groups) - max_states_display
                    label_parts.append(f"  ... +{remaining} more NFA states")
        else:
            label_parts.append("(no binding tree)")

        # Add goal marker
        if node.goal:
            label_parts.append("-" * 20)
            label_parts.append("*** GOAL ***")

        return "\\n".join(label_parts)

    def _collect_leaf_bindings(self, nodes) -> list:
        """
        Recursively collect leaf binding information from binding tree.

        Args:
            nodes: List of BindingNode at current level

        Returns:
            List of (binding_str, nfa_states, is_satisfied, is_witness) tuples
        """
        leaf_info = []

        for node in nodes:
            if node.is_leaf():
                # Format binding context
                binding_dict = node.context.to_dict()
                if binding_dict:
                    sorted_items = sorted(binding_dict.items())
                    binding_str = ", ".join(f"{k}={v}" for k, v in sorted_items)
                else:
                    binding_str = "(root)"

                leaf_info.append((
                    binding_str,
                    node.nfa_states,
                    node.is_satisfied,
                    node.is_witness
                ))
            else:
                # Recurse to children
                if node.children:
                    leaf_info.extend(self._collect_leaf_bindings(list(node.children.values())))

        return leaf_info

    def _has_satisfied_bindings(self, node: 'AugmentedStateNode') -> bool:
        """
        Check if any binding in the tree is marked as satisfied.

        Args:
            node: Augmented state node with binding tree

        Returns:
            True if any binding is satisfied
        """
        if not node.binding_tree:
            return False

        return _check_satisfied_bindings_recursive(node.binding_tree)

    def visualize(self, output_file: str = "product_automaton", view: bool = True, 
                  show_binding_structure: bool = True) -> None:
        """
        Visualize the product automaton using Graphviz.

        Args:
            output_file: Base name for output file (without extension)
            view: Whether to open the visualization automatically
            show_binding_structure: If True (default), show binding tree structure for hierarchical tracking.
                                   If False, show predicates instead.
        """
        dot = Digraph(comment=f'Product Automaton: {self.problem.name}')
        dot.attr(rankdir='LR')
        dot.attr('node', fontname='helvetica')
        dot.attr('edge', fontsize='10', arrowsize='0.7', fontname='helvetica')

        # Add all nodes
        for node in self.nodes.values():
            if self.use_hierarchical_tracking:
                # Hierarchical tracking mode: show binding tree structure or predicates
                if show_binding_structure:
                    label = self._create_hierarchical_label(node)
                else:
                    label = self._create_hierarchical_predicate_label(node)
                shape = 'doubleoctagon' if node.goal else 'box'

                # Color coding: green=goal, blue=initial, lightblue=has satisfied witness
                if node.goal:
                    color = 'green'
                elif node.id == 0:
                    color = 'blue'
                else:
                    # Check if any binding in the tree is satisfied
                    has_satisfied = self._has_satisfied_bindings(node)
                    color = 'lightblue' if has_satisfied else 'black'

            # Tuple tracking visualization removed - using hierarchical tracking instead
            else:
                # Simple mode: show NFA state
                label = f"node_{node.id}\\n@{node.nfa_state_name}"
                shape = 'doublecircle' if node.goal else 'circle'
                color = 'green' if node.goal else 'blue' if node.id == 0 else 'black'

            dot.node(
                str(node.id),
                label,
                shape=shape,
                color=color
            )

        # Add init arrow to initial state
        # Find initial node (id=0)
        initial_node = next((n for n in self.nodes.values() if n.id == 0), None)
        if initial_node:
            dot.node('init', '', shape='point')
            dot.edge('init', str(initial_node.id))

        # Add transitions
        for node in self.nodes.values():
            for action, successors in node.children.items():
                for succ in successors:
                    # Edge label: action name
                    action_label = action.name
                    if action.parameters:
                        action_label += f"({','.join(str(p) for p in action.parameters)})"
                    dot.edge(str(node.id), str(succ.id), label=action_label)

        # Save and optionally view
        dot.render(output_file, view=view, format='pdf', cleanup=True)
        log.info(f"Product automaton visualization saved to {output_file}.pdf")


def create_augmented_automaton(
    domain: Domain,
    problem: Problem,
    nfa: NFA,
    max_states: Optional[int] = None
) -> AugmentedAutomaton:
    """
    Convenience function to create an augmented automaton.

    Automatically uses hierarchical tracking for quantified goals, simple mode otherwise.

    Args:
        domain: PDDL domain
        problem: PDDL problem
        nfa: NFA representing temporal goal
        max_states: Maximum states to explore

    Returns:
        AugmentedAutomaton instance
    """
    # Check if NFA has quantifiers - use hierarchical tracking if so
    if hasattr(nfa, 'qprefix') and nfa.qprefix and not nfa.qprefix.is_empty():
        hierarchical_structure = create_hierarchical_structure(nfa.qprefix)
        return AugmentedAutomaton(
            domain=domain,
            problem=problem,
            nfa=nfa,
            hierarchical_structure=hierarchical_structure,
            use_hierarchical_tracking=True,
            max_states=max_states
        )
    else:
        # Simple mode for non-quantified goals
        return AugmentedAutomaton(
            domain=domain,
            problem=problem,
            nfa=nfa,
            max_states=max_states
        )
