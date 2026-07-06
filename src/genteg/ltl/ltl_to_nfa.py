import logging
import sys
from dataclasses import dataclass
from typing import Optional, Set

from graphviz import Digraph

from .nfa import NFA, NFAState, NFATransition
from .parser import Formula, FormulaType, parse_ltl

log = logging.getLogger('genteg.ltl.ltl_to_nfa')


_node_count = 0

@dataclass
class GraphNode:
    name: str
    incoming: set[str]
    new: frozenset[Formula]
    old: frozenset[Formula]
    next: frozenset[Formula]

    def __eq__(self, other):
        if not isinstance(other, GraphNode):
            return False
        # Two nodes are equal if they have the same formulas in old and next sets
        return (self.old == other.old and self.next == other.next)

    def __hash__(self):
        return hash((
            frozenset(self.old),frozenset(self.next)
        ))
    
    def __str__(self):
        return (f"GraphNode(name={self.name}, "
                f"incoming={{{', '.join(sorted(self.incoming))}}}, "
                f"new={{{', '.join(str(f) for f in sorted(self.new, key=str))}}}, "
                f"old={{{', '.join(str(f) for f in sorted(self.old, key=str))}}}, "
                f"next={{{', '.join(str(f) for f in sorted(self.next, key=str))}}}")
    

def new_name() -> str:
    # return str(uuid.uuid4())
    global _node_count
    _node_count += 1
    return f"n{_node_count}"

def get_new1(formula: Formula) -> frozenset[Formula]:
    """
    Returns the first set of formulas for the next state based on formula type
    Following the pattern:
    φ or ψ     -> {φ} 
    φ until ψ       -> {φ, next (φ until ψ)}
    φ release ψ       -> {ψ, final or next(φ release ψ)}
    """
    match formula.type:
        case FormulaType.OR:
            return frozenset({formula.left})
        case FormulaType.UNTIL:
            return frozenset({formula.left, Formula(type=FormulaType.NEXT, right=formula)})
        case FormulaType.RELEASE:
            return frozenset({formula.right, 
                   Formula(type=FormulaType.OR, 
                          left=Formula(type=FormulaType.FINAL),
                          right=Formula(type=FormulaType.NEXT, right=formula))})
        case _:
            raise ValueError(f"Unsupported formula type: {formula.type}")

def get_new2(formula: Formula) -> frozenset[Formula]:
    """
    Returns the second set of formulas for the next state based on formula type
    Following the pattern:
    φ or ψ     -> {ψ}
    φ until ψ       -> {ψ}
    φ release ψ       -> {φ,ψ}
    """
    match formula.type:
        case FormulaType.OR:
            return frozenset({formula.right})
        case FormulaType.UNTIL:
            return frozenset({formula.right})
        case FormulaType.RELEASE:
            return frozenset({formula.left, formula.right})
        case _:
            raise ValueError(f"Unsupported formula type: {formula.type}")


def is_neg(f1: Formula, f2: Formula) -> bool:
    """Check if f1 is the negation of f2 or vice versa"""
    if f1.type == FormulaType.NOT and f1.right == f2:
        return True
    if f2.type == FormulaType.NOT and f2.right == f1:
        return True
    return False

def split_node(node: GraphNode, new_formulas: frozenset[Formula]) -> GraphNode:
    return GraphNode(
        name=new_name(),
        incoming=node.incoming,
        new=frozenset(node.new.union(new_formulas)),
        old=node.old,
        next=node.next
    )


def expand(node: GraphNode, nodes_set: Set[GraphNode]) -> Set[GraphNode]:
    log.debug(f"Expanding node {node} with nodes set {[node.name for node in nodes_set]}")
    result_set = nodes_set
    
    if not node.new:
        # Check if there exists a node with same old and next sets
        found_existing = False
        for nd in nodes_set: 
            if nd == node:
                log.debug(f"Found existing node {nd.name} with same Old and Next, updating incoming set")
                nd.incoming = nd.incoming.union(node.incoming)
                result_set = nodes_set
                found_existing = True
                break
        log.debug(f"Found existing node in node set status:{found_existing}")
        if not found_existing:
            contains_final = any(formula.type == FormulaType.FINAL for formula in node.old)
            if  not contains_final:
                log.debug("final not found in Old")
                result_set.add(node)
                new_node = GraphNode(
                    name=new_name(),
                    incoming=frozenset({node.name}),
                    new=node.next,
                    old=frozenset(),
                    next=frozenset()
                )
                result_set = expand(new_node, result_set)
            else:
                log.debug("final found in Old")
                if not node.next:
                    log.debug("No content in next field")
                    log.debug("+++++++++++")
                    log.debug(f"add node {node} to node set:{[node.name for node in nodes_set]}")
                    log.debug(nodes_set)
                    log.debug("+++++++++++")
                    result_set.add(node)
                else:
                    log.debug("Content found in next field")
                    log.debug(f"node {node} discarded, current node set:{[node.name for node in nodes_set]}")
                    result_set = nodes_set
    else:
        # Get a formula from new set
        eta = next(iter(node.new))
        log.debug(f"eta: {eta}")

        # Convert EVENTUALLY and GLOBALLY to UNTIL/RELEASE equivalents
        # F(φ) = true U φ  (eventually)
        # G(φ) = false R φ (globally/always)
        converted_eta = eta
        if eta.type == FormulaType.EVENTUALLY:
            log.debug(f"Converting EVENTUALLY to UNTIL: F({eta.right}) -> true U {eta.right}")
            converted_eta = Formula(
                type=FormulaType.UNTIL,
                left=Formula(type=FormulaType.TRUE),
                right=eta.right
            )
        elif eta.type == FormulaType.GLOBALLY:
            log.debug(f"Converting GLOBALLY to RELEASE: G({eta.right}) -> false R {eta.right}")
            converted_eta = Formula(
                type=FormulaType.RELEASE,
                left=Formula(type=FormulaType.FALSE),
                right=eta.right
            )

        # Create new node with updated sets (use original eta to remove, converted for processing)
        node.new = node.new.difference(frozenset({eta}))
        node.old = node.old.union(frozenset({converted_eta}))

        # Use converted formula for further processing
        eta = converted_eta

        if eta.type in [FormulaType.FLUENT, FormulaType.TRUE, FormulaType.FALSE, FormulaType.NOT, FormulaType.FINAL] or (eta.type in [FormulaType.FORALL, FormulaType.EXISTS] and eta.right.type == FormulaType.FLUENT):
            # Check for contradictions
            if (eta.type == FormulaType.FALSE or 
                   any(is_neg(eta, old_f) for old_f in node.old)):
                log.debug(f"Contradiction found for {eta}, removing node {node.name}")
                return result_set
            else:
                #result_set = expand(node, result_set)
                return expand(node,result_set)
    

        elif eta.type == FormulaType.NEXT:
            node.next = node.next.union({eta.right})
            result_set = expand(node, result_set)
            
        elif eta.type == FormulaType.AND:
            node.new = node.new.union(frozenset({eta.left, eta.right}) - node.old)
            result_set = expand(node, result_set)
            
        elif eta.type in [FormulaType.OR, FormulaType.RELEASE, FormulaType.UNTIL]:
            new1 = get_new1(eta)
            new2 = get_new2(eta)

            # Process first branch
            node1 = split_node(node, new1)
            # result_set = expand(node1, result_set)
            # Process second branch
            node2 = split_node(node, new2)

            log.debug("--------------------------------")
            log.debug(f"Splitting node {node.name} with \n{node1.name}: {node1} \n{node2.name}: {node2}")
            log.debug("--------------------------------")
            
            result_set = expand(node1, nodes_set)
            result_set = expand(node2, nodes_set)


        else:
            result_set.add(node)
            
    return result_set




def create_graph(formula: Formula) -> frozenset[GraphNode]:
    """Create the graph for the given LTL formula"""
    initial_node = GraphNode(
        name="ROOT",
        incoming={'init'},
        new=frozenset({formula}),
        old=frozenset(),
        next=frozenset()
    )
    return expand(initial_node, set())




def get_literal_labels(formulas: frozenset[Formula]) -> set[str]:
    """Extract only literal formulas (fluents, true, false, not) from a set of formulas"""
    return {str(f) for f in formulas 
            if f.type in [FormulaType.FLUENT, FormulaType.TRUE, FormulaType.FALSE, FormulaType.NOT, FormulaType.FINAL]
            # and str(f) not in ["final", "not final"]}
    }



def _renormalize_node_names(graph_nodes: Set[GraphNode] | frozenset[GraphNode]) -> tuple[dict[str, str], str]:
    """
    Create a mapping from old node names to clean sequential names (n0, n1, n2, ...).

    Args:
        graph_nodes: Set of GraphNode objects

    Returns:
        Tuple of (name_mapping dict, new_initial_state_name)
    """
    # Find the initial node first to ensure it gets n0
    initial_nodes = [node for node in graph_nodes if 'init' in node.incoming]
    if not initial_nodes:
        raise ValueError("No initial nodes found in graph (no node with 'init' in incoming edges)")

    # Create mapping: initial node gets n0, rest get n1, n2, ...
    name_mapping = {}
    counter = 0

    # Map initial node to n0
    for node in sorted(initial_nodes, key=lambda n: n.name):
        name_mapping[node.name] = f"n{counter}"
        counter += 1

    # Map remaining nodes
    for node in sorted(graph_nodes, key=lambda n: n.name):
        if node.name not in name_mapping:
            name_mapping[node.name] = f"n{counter}"
            counter += 1

    new_initial_names = [name_mapping[node.name] for node in initial_nodes]
    return name_mapping, new_initial_names


def graph_nodes_to_nfa(graph_nodes: Set[GraphNode] | frozenset[GraphNode]) -> NFA:
    """
    Convert a set of GraphNodes from the expansion algorithm to a clean NFA structure.

    Args:
        graph_nodes: Set of GraphNode objects from create_graph()

    Returns:
        NFA object with states and transitions
    """
    # Find the initial node (has 'init' in incoming set)
    initial_nodes = [node for node in graph_nodes if 'init' in node.incoming]

    if not initial_nodes:
        raise ValueError("No initial node found in graph (no node with 'init' in incoming)")

    # Create clean sequential node names (n0, n1, n2, ...)
    name_mapping, new_initial_names = _renormalize_node_names(graph_nodes)
    log.debug(f"Renormalized {len(name_mapping)} node names")

    # Determine accepting states: nodes with empty next set and no "not final" in old
    accepting_node_names = {
        name_mapping[node.name] for node in graph_nodes
        if not node.next and not any(
            f.type == FormulaType.NOT and f.right.type == FormulaType.FINAL
            for f in node.old
        )
    }

    log.debug(f"Found {len(accepting_node_names)} accepting states: {accepting_node_names}")

    # Create NFA with clean initial state name
    nfa = NFA(initial_states=new_initial_names)

    # Add all states with renamed names
    for node in graph_nodes:
        new_name = name_mapping[node.name]
        is_accepting = new_name in accepting_node_names

        # Get literal labels for this state (fluents, true, false, not, final)
        labels = frozenset(
            f for f in node.old
            if f.type in [FormulaType.FLUENT, FormulaType.TRUE, FormulaType.FALSE,
                         FormulaType.NOT, FormulaType.FINAL]
        )

        nfa_state = NFAState(
            name=new_name,
            labels=labels,
            is_accepting=is_accepting
        )
        nfa.add_state(nfa_state)

    # Add transitions based on incoming edges with renamed names
    for node in graph_nodes:
        new_to_name = name_mapping[node.name]
        for incoming_name in node.incoming:
            if incoming_name == 'init':
                # Skip the init pseudo-edge
                continue

            # Map the incoming name to the new name
            # Validate that incoming_name exists in name_mapping
            if incoming_name not in name_mapping:
                log.warning(f"Skipping transition from unmapped node '{incoming_name}' to '{node.name}': "
                           f"incoming node not found in name_mapping")
                continue
            
            new_from_name = name_mapping[incoming_name]

            # Create transition from new_from_name to new_to_name
            # add_transition will validate that both states exist
            nfa.add_transition(new_from_name, new_to_name)

    log.info(f"Created NFA with {len(nfa.states)} states, {len(nfa.transitions)} transitions")
    log.info(f"Initial state: {nfa.initial_states}, Accepting states: {nfa.accepting_states}")

    return nfa


def _format_label(formulas: frozenset[Formula]) -> str:
    """Format a set of formulas as a label string."""
    literal_formulas = [
        f for f in formulas
        if f.type in [FormulaType.FLUENT, FormulaType.TRUE, FormulaType.FALSE,
                     FormulaType.NOT, FormulaType.FINAL]
    ]

    if not literal_formulas:
        return ""

    return ", ".join(str(f) for f in sorted(literal_formulas, key=str))


def _remove_final_labels(nfa: NFA) -> None:
    """
    Remove FINAL labels from all NFA states.

    FINAL is only meaningful at trace endpoints (frontier states),
    not during state space construction. By removing it here,
    we avoid special-case handling throughout the augmented automaton code.

    Args:
        nfa: The NFA to modify (modified in place)
    """
    for state in nfa.states.values():
        if state.labels:
            # Filter out FINAL labels
            state.labels = [
                formula for formula in state.labels
                if not (hasattr(formula, 'type') and formula.type == FormulaType.FINAL)
            ]


def ltl_to_nfa(formula: Formula, minimize: bool = True) -> NFA:
    """
    Convert an LTL formula to an NFA.

    This is the main public interface for LTL to NFA conversion.
    Strips quantifiers from the formula and stores them in the NFA's qprefix.

    Args:
        formula: Parsed LTL formula (may contain quantifiers like forall/exists)
        minimize: Whether to minimize the NFA by merging bisimilar states (default: True)

    Returns:
        NFA representing the quantifier-free formula with quantifier prefix stored

    Example:
        >>> from genteg.ltl.parser import parse_ltl
        >>> from genteg.ltl.ltl_to_nfa import ltl_to_nfa
        >>> formula = parse_ltl("forall(x, until(true, onTable(x)))")
        >>> nfa = ltl_to_nfa(formula)
        >>> print(f"NFA has {len(nfa.states)} states, QPrefix: {nfa.qprefix}")
    """
    from .qprefix import strip_quantifiers_from_formula
    from .minimization import minimize_nfa

    # Strip quantifiers and get the inner quantifier-free formula
    qprefix, quantifier_free_formula = strip_quantifiers_from_formula(formula)

    # Generate graph nodes using the expansion algorithm on quantifier-free formula
    graph_nodes = create_graph(quantifier_free_formula)

    # Convert to clean NFA structure with QPrefix
    nfa = graph_nodes_to_nfa(graph_nodes)
    nfa.qprefix = qprefix

    # Minimize NFA by merging bisimilar states
    if minimize:
        nfa = minimize_nfa(nfa)

    # Remove FINAL labels from all states
    # FINAL is only meaningful at trace endpoints (frontier states),
    # not during state space construction, so we remove it here
    _remove_final_labels(nfa)

    return nfa


def visualize_graph(nodes: Set[GraphNode], output_file: str = "graph"):
    """
    Visualize the graph using Graphviz
    """
    dot = Digraph(comment='LTL Graph')
    dot.attr(rankdir='LR')  # Left to right layout
    dot.attr('node', shape='box')  # Make nodes rectangular
    dot.attr(size='8,5')  # Set canvas size
    dot.attr(ratio='fill')  # Fill the canvas
    
    # Default node settings
    dot.attr('node', 
            shape='circle',    
            style='rounded',      
            height='1.2',
            width='1.2',
            fontname='helvetica')
    
    # Default edge settings
    dot.attr('edge', 
            fontsize='10',
            arrowsize='0.7',
            fontname='helvetica')
    
    #The set of final states are the ones with node.next empty and not final is not in node.old
    # final_states = {node.name for node in nodes if not node.next and "final" not in node.old}
    final_states = {
    node.name for node in nodes 
    if not node.next and not any(
        f.type == FormulaType.NOT and f.right.type == FormulaType.FINAL 
        for f in node.old
    )
    }

    # Add all nodes
    for node in nodes:
        # Create label with node information
        literal_labels = get_literal_labels(node.old)
        label = f"Node {node.name}\n"
        label += "--------------------------------\n"
        if literal_labels:
            label += f"Label: {{{', '.join(literal_labels)}}}\n"

        shape = 'doublecircle' if node.name in final_states else 'circle'
        dot.node(node.name, label, shape=shape)
    
    # Add all edges
    for node in nodes:
        for incoming in node.incoming:
            if incoming == 'init':
                dot.edge("init", node.name, "start")
            else:
                dot.edge(str(incoming), node.name)
    
    # Save the graph
    dot.render(output_file, view=True, format='pdf',cleanup=True)


if __name__ == "__main__":
    """
    Example demonstrating LTL to NFA conversion with visualization.

    For comprehensive testing, see tests/test_ltl2nfa.py
    """
    sys.setrecursionlimit(1000)

    # Example: eventually (P(x) or Q(x))
    #formula = parse_ltl("forall(x,or(until(true, P(x)), until(true, Q(x))))")
    formula = parse_ltl(f"forall(x, forall(y, or(not(on(x,y)), eventually(onTable(x)))))" )
    #formula = parse_ltl(f"until(true, onTable(x))")

    log.info("Input formula: %s", formula)

    # Convert to NFA without minimization first (for comparison)
    log.info("\n" + "=" * 80)
    log.info("WITHOUT MINIMIZATION")
    log.info("=" * 80)
    nfa_unminimized = ltl_to_nfa(formula, minimize=False)
    log.info("%s", nfa_unminimized)

    # Convert to NFA with minimization
    log.info("\n" + "=" * 80)
    log.info("WITH MINIMIZATION")
    log.info("=" * 80)
    nfa = ltl_to_nfa(formula, minimize=True)
    log.info("%s", nfa)

    # Visualize both NFAs and the graph
    try:
        from .qprefix import strip_quantifiers_from_formula
        qprefix, quantifier_free_formula = strip_quantifiers_from_formula(formula)
        log.info("Quantifiers stripped: %s", qprefix)
        log.info("Quantifier-free formula: %s", quantifier_free_formula)

        # Visualize graph
        graph = create_graph(quantifier_free_formula)
        log.info("Visualizing graph with %d nodes...", len(graph))
        visualize_graph(graph, output_file="graph")
        log.info("Graph saved to 'graph.pdf'")

        # Visualize unminimized NFA
        log.info("Visualizing unminimized NFA with %d states...", len(nfa_unminimized.states))
        nfa_unminimized.visualize(output_file="nfa_unminimized", view=False)
        log.info("Unminimized NFA saved to 'nfa_unminimized.pdf'")

        # Visualize minimized NFA
        log.info("Visualizing minimized NFA with %d states...", len(nfa.states))
        nfa.visualize(output_file="nfa_minimized", view=False)
        log.info("Minimized NFA saved to 'nfa_minimized.pdf'")

        log.info("\n" + "=" * 80)
        log.info("COMPARISON")
        log.info("=" * 80)
        states_reduced = len(nfa_unminimized.states) - len(nfa.states)
        trans_reduced = len(nfa_unminimized.transitions) - len(nfa.transitions)
        log.info("States: %d -> %d (reduced by %d)", len(nfa_unminimized.states), len(nfa.states), states_reduced)
        log.info("Transitions: %d -> %d (reduced by %d)", len(nfa_unminimized.transitions), len(nfa.transitions), trans_reduced)

    except Exception as e:
        log.error("Visualization failed: %s", e, exc_info=True)
    