import logging
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from pddl.core import Problem

from ..ltl.parser import FormulaType
from ..ltl.qprefix import QPrefix, QuantifierType

log = logging.getLogger('genteg.tracking.hierarchical')


@dataclass
class InequalityConstraint:
    """
    Constraint that two variables must be different.

    Attributes:
        var1: First variable name
        var2: Second variable name
    """
    var1: str
    var2: str

    def __str__(self) -> str:
        return f"{self.var1} ≠ {self.var2}"

    def __repr__(self) -> str:
        return f"InequalityConstraint('{self.var1}', '{self.var2}')"

    def applies_to(self, binding1: str, binding2: str) -> bool:
        """Check if this constraint means binding1 and binding2 must be different."""
        return binding1 == binding2


def get_objects_of_type(problem: Problem, type_name: Optional[str]) -> List[str]:
    """Get all objects of a given type from a PDDL problem."""
    if type_name is None:
        return [obj.name for obj in problem.objects]

    matching_objects = []
    for obj in problem.objects:
        if hasattr(obj, 'type_tags'):
            if type_name.lower() in {t.lower() for t in obj.type_tags}:
                matching_objects.append(obj.name)
        elif hasattr(obj, 'type') and obj.type:
            if obj.type.lower() == type_name.lower():
                matching_objects.append(obj.name)

    if not matching_objects:
        return [obj.name for obj in problem.objects]

    return matching_objects


def check_constraints(
    bindings: Dict[str, str],
    constraints: List[InequalityConstraint]
) -> bool:
    """Check if variable bindings satisfy all constraints."""
    for constraint in constraints:
        obj1 = bindings.get(constraint.var1)
        obj2 = bindings.get(constraint.var2)

        if obj1 is None or obj2 is None:
            continue

        if constraint.applies_to(obj1, obj2):
            return False

    return True


"""
Hierarchical Tracking for Nested Quantifiers in FO-LTL_f Goals.

This module provides a tree-based tracking structure to handle arbitrarily nested
quantifiers like forall x. exists y. forall z. F phi(x,y,z).

Each tree level corresponds to a quantifier in the prefix, and each node
tracks NFA states for that binding context.
"""

@dataclass(frozen=True)
class BindingContext:
    """
    A binding context represents a partial variable assignment at some quantifier level.

    For ∀x. ∃y. ∀z. φ(x,y,z), examples:
    - Level 0: {} (no bindings yet)
    - Level 1: {x: block1} (x is bound)
    - Level 2: {x: block1, y: loc1} (x and y are bound)
    - Level 3: {x: block1, y: loc1, z: block2} (all bound)

    Attributes:
        bindings: Variable to object mappings
        level: Quantifier nesting level (0-indexed)
    """
    bindings: FrozenSet[Tuple[str, str]]  # frozenset of (var, obj) pairs
    level: int

    def to_dict(self) -> Dict[str, str]:
        """Convert to regular dictionary."""
        return dict(self.bindings)

    def with_binding(self, var: str, obj: str, new_level: int) -> 'BindingContext':
        """Create new context with additional binding."""
        new_bindings = set(self.bindings)
        new_bindings.add((var, obj))
        return BindingContext(frozenset(new_bindings), new_level)

    def __str__(self) -> str:
        bindings_str = ", ".join(f"{k}={v}" for k, v in sorted(self.bindings))
        return f"Level{self.level}({bindings_str})"


@dataclass
class BindingNode:
    """
    A node in the hierarchical binding tree.

    Each node represents a specific variable binding at a quantifier level.
    For universal quantifiers, we create nodes for ALL objects.
    For existential quantifiers, we create nodes only for valid witnesses.

    Attributes:
        context: The binding context (all variables bound up to this level)
        quantifier_type: Type of quantifier at this level (FORALL or EXISTS)
        variable: Variable name at this level
        object_value: Object bound to this variable
        nfa_states: Set of NFA states for this binding context (powerset construction)
        children: Child nodes at the next quantifier level (keyed by object)
        is_witness: True if this is a valid existential witness
        is_satisfied: True if this binding is permanently satisfied (for pruning)
        is_failed: True if this binding is permanently failed (for pruning)
    """
    context: BindingContext
    quantifier_type: QuantifierType
    variable: str
    object_value: str
    nfa_states: FrozenSet[str]
    children: Dict[str, 'BindingNode'] = field(default_factory=dict)
    is_witness: bool = True
    is_satisfied: bool = False
    is_failed: bool = False

    def is_leaf(self) -> bool:
        """Check if this is a leaf node (no more quantifiers below)."""
        return len(self.children) == 0

    def has_accepting_state(self, accepting_states: FrozenSet[str]) -> bool:
        """Check if any NFA state in this node is accepting."""
        return any(state in accepting_states for state in self.nfa_states)

    def __str__(self) -> str:
        witness_str = "is witness" if self.is_witness else "not witness"
        status_str = ""
        if self.is_satisfied: status_str = "[SAT]"
        if self.is_failed: status_str = "[FAIL]"
        return f"{self.variable}={self.object_value}@{{{','.join(sorted(self.nfa_states))}}}[{witness_str}]{status_str}"


@dataclass
class HierarchicalTrackingStructure:
    """
    Hierarchical tracking structure for nested quantifiers.

    Instead of flat tuples, we track quantifier levels and build a tree
    where each level represents one quantifier.

    Attributes:
        quantifier_levels: Ordered list of quantifier levels (outermost to innermost)
        constraints: Inequality constraints between variables
        total_levels: Total number of quantifier levels
    """
    quantifier_levels: List[Tuple[QuantifierType, str, Optional[str]]]  # (type, var, var_type)
    constraints: List[InequalityConstraint]

    @property
    def total_levels(self) -> int:
        return len(self.quantifier_levels)

    def get_level_info(self, level: int) -> Tuple[QuantifierType, str, Optional[str]]:
        """Get quantifier info at a specific level."""
        return self.quantifier_levels[level]

    def get_outermost_quantifier(self) -> Optional[QuantifierType]:
        """Get the outermost quantifier type."""
        if self.quantifier_levels:
            return self.quantifier_levels[0][0]
        return None

    def __str__(self) -> str:
        levels_str = "\n".join(
            f"  Level {i}: {qtype.value} {var}{':'+vtype if vtype else ''}"
            for i, (qtype, var, vtype) in enumerate(self.quantifier_levels)
        )
        return f"HierarchicalTrackingStructure:\n{levels_str}\n  Constraints: {self.constraints}"


def create_hierarchical_structure(qprefix: QPrefix, add_inequality_constraints: bool = True) -> HierarchicalTrackingStructure:
    """
    Create hierarchical tracking structure from quantifier prefix.

    This preserves the nesting order of quantifiers, unlike the flat structure
    which only tracks universal variables.

    Args:
        qprefix: Quantifier prefix with potentially nested quantifiers
        add_inequality_constraints: If True, automatically add inequality constraints
                                   between distinct quantifiers of the same type (default: True)

    Returns:
        HierarchicalTrackingStructure with all quantifier levels
    """
    quantifier_levels = []

    for qvar in qprefix.quantifiers:
        quantifier_levels.append((qvar.quantifier, qvar.variable, qvar.var_type))

    # Generate inequality constraints between distinct quantified variables
    # For ∀x. ∀y. φ(x,y), we add the constraint x ≠ y
    constraints = []
    if add_inequality_constraints and len(quantifier_levels) >= 2:
        # Add pairwise inequality constraints between variables of the same type
        for i in range(len(quantifier_levels)):
            for j in range(i + 1, len(quantifier_levels)):
                qtype1, var1, vtype1 = quantifier_levels[i]
                qtype2, var2, vtype2 = quantifier_levels[j]

                # Add constraint if variables have the same type
                if vtype1 == vtype2:
                    constraint = InequalityConstraint(var1, var2)
                    constraints.append(constraint)
                    log.debug(f"Added inequality constraint: {constraint}")

    log.info(f"Created hierarchical structure with {len(quantifier_levels)} levels and {len(constraints)} constraints")

    return HierarchicalTrackingStructure(
        quantifier_levels=quantifier_levels,
        constraints=constraints
    )


def build_binding_tree(
    hierarchical_structure: HierarchicalTrackingStructure,
    problem: 'Problem',
    initial_nfa_state: str,
    level: int = 0,
    parent_context: Optional[BindingContext] = None
) -> List[BindingNode]:
    """
    Recursively build the binding tree for all quantifier levels.

    For universal quantifiers (∀), enumerate ALL objects of the type.
    For existential quantifiers (∃), initially create nodes for all candidates
    (witnesses will be validated during progression).

    This function respects inequality constraints: if constraints specify that
    certain variables must be different, bindings that violate these constraints
    are filtered out.

    Args:
        hierarchical_structure: The hierarchical tracking structure
        problem: PDDL problem (for object enumeration)
        initial_nfa_state: Initial NFA state name
        level: Current quantifier level (0-indexed)
        parent_context: Parent binding context

    Returns:
        List of binding nodes at this level
    """
    if level >= hierarchical_structure.total_levels:
        # Base case: reached leaf level
        return []

    qtype, var_name, var_type = hierarchical_structure.get_level_info(level)

    # Get objects of this type
    objects = get_objects_of_type(problem, var_type)

    if not objects:
        # This should not happen now that get_objects_of_type falls back to all objects
        log.error(f"No objects found at all for variable {var_name} at level {level}")
        return []

    # Create initial binding context
    if parent_context is None:
        parent_context = BindingContext(frozenset(), 0)

    nodes = []

    for obj in objects:
        # Create context for this binding
        context = parent_context.with_binding(var_name, obj, level)

        # Check if this binding violates any constraints
        bindings_dict = context.to_dict()
        if not check_constraints(bindings_dict, hierarchical_structure.constraints):
            # Skip this binding - it violates a constraint
            log.debug(f"Skipping binding {var_name}={obj} at level {level} - violates constraints")
            continue

        # Create node for this binding
        node = BindingNode(
            context=context,
            quantifier_type=qtype,
            variable=var_name,
            object_value=obj,
            nfa_states=frozenset({initial_nfa_state}),  # Start in initial state
            is_witness=True  # All bindings are potential witnesses (existential validated during goal check)
        )

        # Recursively build children at next level
        if level + 1 < hierarchical_structure.total_levels:
            child_nodes = build_binding_tree(
                hierarchical_structure,
                problem,
                initial_nfa_state,
                level + 1,
                context
            )
            node.children = {child.object_value: child for child in child_nodes}

        nodes.append(node)

    log.debug(f"Level {level} ({qtype.value} {var_name}): created {len(nodes)} nodes")

    return nodes


def _node_satisfies_goal_recursive(
    node: BindingNode,
    accepting_states: FrozenSet[str]
) -> bool:
    """
    Check if a single node satisfies the goal recursively.

    This is called by check_goal_recursive to evaluate individual nodes.
    For leaf nodes, checks NFA state membership. For internal nodes,
    recursively evaluates children according to their quantifier type.

    Args:
        node: Binding node to check
        accepting_states: Set of accepting NFA state names

    Returns:
        True if this node (and its children, if any) satisfy the goal
    """
    # Check pruning flags first
    if node.is_satisfied:
        return True
    if node.is_failed:
        return False

    if node.is_leaf():
        # Leaf node: check if any NFA state is accepting
        return node.has_accepting_state(accepting_states)

    # Internal node: recursively check children
    if not node.children:
        return False

    # Get quantifier type from first child (all children have same type)
    child_quantifier = list(node.children.values())[0].quantifier_type
    
    # Validate that all children at the same level have the same quantifier type
    # This should be true by construction, but validate to catch any structural issues
    child_quantifiers = {c.quantifier_type for c in node.children.values()}
    assert len(child_quantifiers) == 1, \
        f"All children at same level must have same quantifier type, found: {child_quantifiers}"

    # Recurse to check children with appropriate quantifier semantics
    return check_goal_recursive(
        list(node.children.values()),
        accepting_states,
        child_quantifier
    )


def check_goal_recursive(
    nodes: List[BindingNode],
    accepting_states: FrozenSet[str],
    level_quantifier: QuantifierType
) -> bool:
    """
    Recursively check if the binding tree satisfies the goal.

    Applies quantifier semantics level-by-level:
    - For ∀: ALL nodes at this level must satisfy (recursively)
    - For ∃: AT LEAST ONE valid witness must satisfy

    Args:
        nodes: List of binding nodes at current level
        accepting_states: Set of accepting NFA state names
        level_quantifier: Quantifier type at this level

    Returns:
        True if goal is satisfied according to quantifier semantics
    """
    if not nodes:
        # No nodes at this level
        if level_quantifier == QuantifierType.FORALL:
            return True  # Vacuously true for universal
        else:
            return False  # No witness for existential

    # Apply quantifier semantics at this level
    if level_quantifier == QuantifierType.FORALL:
        # Universal: ALL nodes must satisfy
        return all(_node_satisfies_goal_recursive(node, accepting_states)
                   for node in nodes)
    else:
        # Existential: AT LEAST ONE valid witness must satisfy
        return any(node.is_witness and _node_satisfies_goal_recursive(node, accepting_states)
                   for node in nodes)


def _collect_leaf_predicates_recursive(
    node: BindingNode,
    predicates: List['Predicate'],
    nfa_predicate_name: str
) -> None:
    """
    Recursively collect predicates from leaf nodes.

    Traverses the binding tree and creates PDDL predicates for each leaf node.
    Each leaf represents a complete variable binding with associated NFA states.

    Args:
        node: Current binding node to process
        predicates: List to accumulate predicates (modified in-place)
        nfa_predicate_name: Prefix for NFA state predicates
    """
    from pddl.logic import Predicate, Constant

    if node.is_leaf():
        # Leaf node: create predicates for each NFA state
        binding_dict = node.context.to_dict()
        sorted_vars = sorted(binding_dict.keys())
        constants = [Constant(binding_dict[var]) for var in sorted_vars]

        for nfa_state in node.nfa_states:
            pred_name = f"{nfa_predicate_name}_{nfa_state}"
            pred = Predicate(pred_name, *constants)
            predicates.append(pred)
    else:
        # Internal node: recurse to children
        for child in node.children.values():
            _collect_leaf_predicates_recursive(child, predicates, nfa_predicate_name)


def flatten_binding_tree_to_predicates(
    nodes: List[BindingNode],
    nfa_predicate_name: str = "at_nfa"
) -> List['Predicate']:
    """
    Convert binding tree to flat list of NFA predicates for augmented state.

    For each leaf binding context with NFA states, creates predicates like:
    at_nfa_q0(x, y, z) for binding {x: a, y: b, z: c} in state q0

    Args:
        nodes: Root nodes of binding tree
        nfa_predicate_name: Prefix for NFA state predicates

    Returns:
        List of PDDL predicates representing NFA tracking
    """
    predicates = []

    for node in nodes:
        _collect_leaf_predicates_recursive(node, predicates, nfa_predicate_name)

    return predicates


def create_per_object_nfa_predicates(
    nodes: List[BindingNode],
    nfa_predicate_name: str = "nfa_at",
    nfa=None,
) -> List['Predicate']:
    """Create unary NFA predicates for each object indicating their NFA state.

    For each object bound in the binding tree, creates predicates like
    nfa_at_n0(obj) if obj is at NFA state n0. This lets DL-plan generate
    features that quantify over individual objects by NFA progress.

    Args:
        nodes: Root nodes of binding tree
        nfa_predicate_name: Prefix for per-object NFA predicates

    Returns:
        List of unary PDDL predicates representing per-object NFA state
    """
    from pddl.logic import Predicate, Constant
    
    # Track object -> set of NFA states they're in
    object_nfa_states: Dict[str, Set[str]] = {}
    
    # Collect all object-NFA state mappings from the binding tree
    _collect_object_nfa_states_recursive(nodes, object_nfa_states, nfa=nfa)
    
    # Create unary predicates for each object-state pair
    predicates = []
    for obj_name, nfa_states in object_nfa_states.items():
        for nfa_state in nfa_states:
            pred = Predicate(f"{nfa_predicate_name}_{nfa_state}", Constant(obj_name))
            predicates.append(pred)
            
    return predicates


def _compute_nfa_state_priority(nfa) -> Dict[str, int]:
    """Compute priority for each NFA state based on progression from initial states.

    Uses longest-path from initial states (excluding self-loops) so that
    states deeper in the progression get higher priority. This correctly
    orders e.g. n0 (initial) < n5 (post-phase-1) < n3 (accepting).

    Args:
        nfa: NFA object with states and transitions

    Returns:
        Dict mapping state name to integer priority (higher = more progressed)
    """
    if nfa is None:
        return {"n2": 2, "n1": 1, "n0": 0}

    # Build forward transition graph (excluding self-loops)
    forward: Dict[str, Set[str]] = {s: set() for s in nfa.states}
    transitions = nfa.transitions if isinstance(nfa.transitions, list) else []
    for t in transitions:
        from_state = t.from_state if hasattr(t, 'from_state') else t[0]
        to_state = t.to_state if hasattr(t, 'to_state') else t[1]
        if from_state != to_state:  # Skip self-loops
            forward[from_state].add(to_state)

    # Compute longest path from any initial state via iterative relaxation
    dist: Dict[str, int] = {s: 0 if nfa.states[s].is_initial else -1
                            for s in nfa.states}

    # Relax edges repeatedly (at most |V| times for DAGs, handles cycles too)
    num_states = len(nfa.states)
    for _ in range(num_states):
        updated = False
        for s in nfa.states:
            if dist[s] < 0:
                continue
            for t in forward.get(s, set()):
                if dist[t] < dist[s] + 1:
                    dist[t] = dist[s] + 1
                    updated = True
        if not updated:
            break

    return dist


def _collect_object_nfa_states_recursive(
    nodes: List[BindingNode],
    object_nfa_states: Dict[str, Set[str]],
    nfa=None,
) -> None:
    """Collect NFA states for each object at the outermost (forall) variable.

    For each root-level node, records only the most progressed NFA state
    across all leaf descendants. This avoids spurious nfa_at_n0 on
    already-satisfied objects that appear as candidate witnesses for other
    still-unsatisfied objects.

    Priority is computed dynamically from the NFA structure (distance to
    accepting states), not hardcoded.

    Args:
        nodes: Root-level binding nodes (one per forall-bound object)
        object_nfa_states: Dict mapping object names to sets of NFA states (modified in-place)
        nfa: Optional NFA for dynamic priority computation
    """
    state_priority = _compute_nfa_state_priority(nfa)

    for node in nodes:
        obj_name = node.object_value
        if obj_name not in object_nfa_states:
            object_nfa_states[obj_name] = set()

        # Find the single best NFA state across all leaf descendants
        all_leaf_states: Set[str] = set()
        _collect_all_leaf_states(node, all_leaf_states)

        if all_leaf_states:
            # Only expose the single most-progressed state for this object
            best = max(all_leaf_states, key=lambda s: state_priority.get(s, -1))
            object_nfa_states[obj_name].add(best)


def _collect_all_leaf_states(node: BindingNode, result: Set[str]) -> None:
    """Collect all NFA states from all leaf descendants of a node."""
    if node.is_leaf():
        result.update(node.nfa_states)
    else:
        for child in node.children.values():
            _collect_all_leaf_states(child, result)


def _collect_best_leaf_states(
    node: BindingNode,
    result: Set[str],
    priority: Dict[str, int],
) -> None:
    """Collect the best (most progressed) NFA states from leaf descendants."""
    if node.is_leaf():
        # Prefer the highest-priority state among the leaf's nfa_states
        if node.nfa_states:
            best = max(node.nfa_states, key=lambda s: priority.get(s, -1))
            result.add(best)
    else:
        for child in node.children.values():
            _collect_best_leaf_states(child, result, priority)


def _collect_leaf_data_for_serialization(
    node: BindingNode,
    leaf_data: List[Tuple[Tuple[str, ...], FrozenSet[str]]]
) -> None:
    """
    Recursively collect data from leaf nodes for serialization.

    Extracts binding values and NFA states from leaf nodes to create
    a hashable representation of the tree structure.

    Args:
        node: Current binding node to process
        leaf_data: List to accumulate (binding_tuple, nfa_states) pairs
    """
    if node.is_leaf():
        # Extract binding values in sorted variable order
        binding_dict = node.context.to_dict()
        sorted_vars = sorted(binding_dict.keys())
        value_tuple = tuple(binding_dict[var] for var in sorted_vars)
        
        # Canonical Pruning ensures nfa_states is already canonicalized if satisfied/failed
        leaf_data.append((value_tuple, node.nfa_states))
    else:
        # Internal node: recurse to children
        for child in node.children.values():
            _collect_leaf_data_for_serialization(child, leaf_data)


def serialize_binding_tree(nodes: List[BindingNode]) -> FrozenSet[Tuple[Tuple[str, ...], FrozenSet[str]]]:
    """
    Create a hashable key from binding tree for state deduplication.

    Extracts (binding_path, nfa_states) pairs from all leaf nodes
    to create a unique fingerprint of the tree state.

    Args:
        nodes: Root nodes of binding tree

    Returns:
        Frozenset of (variable_values_tuple, nfa_states) pairs
    """
    leaf_data = []

    for node in nodes:
        _collect_leaf_data_for_serialization(node, leaf_data)

    return frozenset(leaf_data)


def _progress_single_node(
    node: BindingNode,
    new_state: 'State',
    nfa: 'NFA'
) -> BindingNode:
    """
    Recursively progress a single binding node and its children.

    Updates NFA states based on enabled transitions from the new PDDL state.
    Uses powerset construction: computes union of all enabled successor states.
    
    Implements Canonical Sink Pruning:
    - Detects Universal Sinks (Always Accepting) -> Maps to canonical universal sink
    - Detects Reject Sinks (Never Accepting) -> Maps to canonical reject sink
    - Sets is_satisfied / is_failed flags

    Args:
        node: Binding node to progress
        new_state: New PDDL state after action
        nfa: NFA automaton

    Returns:
        New binding node with updated NFA states
    """
    # If node is already permanently satisfied or failed, keep it that way
    if node.is_satisfied:
        return BindingNode(
            context=node.context,
            quantifier_type=node.quantifier_type,
            variable=node.variable,
            object_value=node.object_value,
            nfa_states=node.nfa_states, # Already canonical
            is_witness=node.is_witness,
            is_satisfied=True,
            is_failed=False,
            children={} # Structure is static
        )
        
    if node.is_failed:
        return BindingNode(
            context=node.context,
            quantifier_type=node.quantifier_type,
            variable=node.variable,
            object_value=node.object_value,
            nfa_states=node.nfa_states,
            is_witness=node.is_witness,
            is_satisfied=False,
            is_failed=True,
            children={}
        )

    bindings = node.context.to_dict()

    # Compute successor NFA states (powerset construction)
    all_successors = set()

    for current_nfa_state in node.nfa_states:
        # Check enabled transitions from this state
        enabled_successors = _get_enabled_nfa_transitions(
            current_nfa_state,
            new_state,
            bindings,
            nfa
        )
        all_successors.update(enabled_successors)

        # Check self-loop (stay in current state)
        nfa_state_obj = nfa.states[current_nfa_state]
        if _check_state_labels(nfa_state_obj, new_state, bindings):
            all_successors.add(current_nfa_state)

    # If no successors, stay in current states
    if not all_successors:
        all_successors = set(node.nfa_states)

    # --- CANONICAL SINK PRUNING LOGIC ---
    is_sat = False
    is_fail = False
    
    # Check if all successors are universal sinks
    if nfa.universal_sinks and all_successors.issubset(nfa.universal_sinks):
        if nfa.canonical_universal_sink:
            all_successors = {nfa.canonical_universal_sink}
            is_sat = True
            
    # Check if all successors are reject sinks
    elif nfa.reject_sinks and all_successors.issubset(nfa.reject_sinks):
        if nfa.canonical_reject_sink:
            all_successors = {nfa.canonical_reject_sink}
            is_fail = True

    # Create new node with updated states
    new_node = BindingNode(
        context=node.context,
        quantifier_type=node.quantifier_type,
        variable=node.variable,
        object_value=node.object_value,
        nfa_states=frozenset(all_successors),
        is_witness=node.is_witness,
        is_satisfied=is_sat,
        is_failed=is_fail
    )

    # Recursively progress children
    if node.children:
        new_children = {}
        for obj, child in node.children.items():
            new_children[obj] = _progress_single_node(child, new_state, nfa)
        new_node.children = new_children

    return new_node


def progress_binding_tree(
    nodes: List[BindingNode],
    new_state: 'State',
    nfa: 'NFA',
    hierarchical_structure: HierarchicalTrackingStructure
) -> List[BindingNode]:
    """
    Update binding tree with new NFA states after a planning action.

    Uses powerset construction: each node can be in multiple NFA states.
    Recursively progresses all nodes in the tree.

    Args:
        nodes: Current binding tree (root level)
        new_state: New PDDL state after action
        nfa: NFA automaton
        hierarchical_structure: Structure defining quantifier levels

    Returns:
        New binding tree with updated NFA states
    """
    # Progress all root nodes
    return [_progress_single_node(node, new_state, nfa) for node in nodes]


def _get_enabled_nfa_transitions(
    current_nfa_state: str,
    pddl_state: 'State',
    bindings: Dict[str, str],
    nfa: 'NFA'
) -> set:
    """
    Get enabled NFA transitions from current state given PDDL state and bindings.

    Args:
        current_nfa_state: Current NFA state name
        pddl_state: Current PDDL state
        bindings: Variable to object bindings
        nfa: NFA automaton

    Returns:
        Set of successor NFA state names
    """
    successors = set()

    for transition in nfa.transitions:
        if transition.from_state != current_nfa_state:
            continue

        # Check if target state's labels are satisfied
        target_state = nfa.states[transition.to_state]

        if _check_state_labels(target_state, pddl_state, bindings):
            successors.add(transition.to_state)

    return successors


def _check_state_labels(
    nfa_state: 'NFAState',
    pddl_state: 'State',
    bindings: Dict[str, str],

) -> bool:
    """
    Check if all labels on an NFA state are satisfied in the PDDL state.

    Args:
        nfa_state: NFA state object with labels
        pddl_state: Current PDDL state
        bindings: Variable to object bindings
     

    Returns:
        True if all labels are satisfied
    """
    if not nfa_state.labels:
        return True  # No labels to check

    for formula in nfa_state.labels:
        formula_str = str(formula)

        # Handle true/false literals
        if formula_str.lower() == "true":
            continue
        if formula_str.lower() == "false":
            return False

        # Ground the formula with bindings
        grounded = _ground_formula(formula_str, bindings)

        # Check if grounded formula is in PDDL state
        if not _evaluate_grounded_formula(grounded, pddl_state):
            return False

    return True


def _ground_formula(formula: str, bindings: Dict[str, str]) -> str:
    """Ground a formula by substituting variable bindings.

    Uses word-boundary-aware replacement to avoid corrupting predicate names
    and constants that contain the variable name as a substring.
    E.g., binding o->obj1 should NOT replace the 'o' in 'room2' or 'at-obj'.
    """
    import re
    grounded = formula
    for var, obj in bindings.items():
        # Match the variable only as a whole token (not inside words)
        # Word boundary: preceded/followed by comma, paren, start/end, or whitespace
        grounded = re.sub(r'(?<![a-zA-Z0-9_-])' + re.escape(var) + r'(?![a-zA-Z0-9_-])', obj, grounded)
    return grounded


def _evaluate_grounded_formula(formula: str, pddl_state: 'State') -> bool:
    """
    Check if a grounded formula is satisfied in the PDDL state.

    Supports:
        - Positive predicates: "at(pkg1, depot)"
        - Negated predicates: "NOT(at(pkg1, depot))"
        - Boolean literals: "true", "false"

    Args:
        formula: Grounded formula string
        pddl_state: Current PDDL state

    Returns:
        True if formula is satisfied in the state
    """
    stripped = formula.strip()
    if stripped.lower() == "true":
        return True
    if stripped.lower() == "false":
        return False

    # Handle negation: NOT(...) or not(...)
    if stripped.upper().startswith("NOT(") and stripped.endswith(")"):
        inner = stripped[4:-1]  # strip "NOT(" and ")"
        return not _evaluate_grounded_formula(inner, pddl_state)

    # Parse formula: "predicateName(arg1, arg2, ...)"
    if '(' in stripped and ')' in stripped:
        pred_name = stripped[:stripped.index('(')]
        args_str = stripped[stripped.index('(') + 1:stripped.rindex(')')]
        args = [a.strip() for a in args_str.split(',')] if args_str else []
    else:
        # Propositional predicate
        pred_name = stripped
        args = []

    # Check if predicate is in PDDL state
    for pred in pddl_state:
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


def _traverse_and_count_nodes(
    node: BindingNode,
    depth: int,
    stats: Dict[str, int]
) -> None:
    """
    Recursively traverse tree and accumulate statistics.

    Counts total nodes, leaf nodes, and tracks maximum depth encountered.

    Args:
        node: Current binding node to process
        depth: Current depth in the tree (0-indexed from root)
        stats: Dictionary to accumulate statistics (modified in-place)
    """
    stats['total_nodes'] += 1
    stats['max_depth'] = max(stats['max_depth'], depth)

    if node.is_leaf():
        stats['leaf_nodes'] += 1
    else:
        # Recurse to children at next depth level
        for child in node.children.values():
            _traverse_and_count_nodes(child, depth + 1, stats)


def count_binding_tree_nodes(nodes: List[BindingNode]) -> Dict[str, int]:
    """
    Count statistics about the binding tree.

    Args:
        nodes: Root nodes of binding tree

    Returns:
        Dictionary with statistics:
        - total_nodes: Total number of nodes in tree
        - leaf_nodes: Number of leaf nodes
        - max_depth: Maximum depth of tree
    """
    stats = {
        'total_nodes': 0,
        'leaf_nodes': 0,
        'max_depth': 0
    }

    for node in nodes:
        _traverse_and_count_nodes(node, 0, stats)

    return stats


