"""
Visualize NFA constructed from the LTL formula in test_hierarchical_implementation.

This script extracts and visualizes just the NFA (before augmentation with PDDL states).
"""

from pathlib import Path
import logging
from graphviz import Digraph
from genteg.planning.problem import load_temporal_problem
from genteg.ltl.ltl_to_nfa import ltl_to_nfa

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s - %(message)s'
)
log = logging.getLogger(__name__)

def visualize_nfa_graphviz(nfa, output_file: str = "nfa", view: bool = True):
    """
    Visualize an NFA using Graphviz.

    Args:
        nfa: The NFA object to visualize
        output_file: Output filename (without extension)
        view: Whether to open the file after rendering
    """
    dot = Digraph(comment='NFA')
    dot.attr(rankdir='LR')  # Left to right layout

    # Add invisible start node for initial state arrow
    dot.node('__start__', '', shape='none', width='0', height='0')

    # Add all states
    for state_name, state in nfa.states.items():
        # Determine node shape
        if state.is_accepting:
            shape = 'doublecircle'
        else:
            shape = 'circle'

        # Create label with state name and any labels
        label = state_name
        if state.labels:
            label += '\\n' + ', '.join(str(l) for l in state.labels)

        dot.node(state_name, label, shape=shape)

        # Add arrow from start to initial states
        if state.is_initial:
            dot.edge('__start__', state_name)

    # Add all transitions
    for trans in nfa.transitions:
        # Format the guard label
        guard_label = trans.guard if trans.guard != 'true' else ' '
        dot.edge(trans.from_state, trans.to_state, label=guard_label)

    # Render
    dot.render(output_file, view=view, format='pdf', cleanup=True)

def visualize_nfa():
    """
    Visualize the NFA from the hierarchical implementation test.
    """

    log.info("=" * 80)
    log.info("NFA Visualization for Hierarchical Test")
    log.info("=" * 80)

    # Load the problem with quantified goal
    folder_path = Path("domains/robot")

    log.info("\n1. Loading temporal problem...")
    temp_prob = load_temporal_problem(
        domain_file=str(folder_path / "domain.pddl"),
        problem_file=str(folder_path / "problem_p1_smaller.pddl"),
        temporal_goal_file=str(folder_path / "p1.yaml")
    )
    log.info(f"   Problem: {temp_prob.problem.name}")
    log.info(f"   Temporal goal: {temp_prob.temporal_goal_str}")

    # Create NFA
    log.info("\n2. Converting LTL to NFA...")
    nfa = ltl_to_nfa(temp_prob.temporal_goal, minimize=True)
    log.info(f"   States: {len(nfa.states)}")
    log.info(f"   Initial states: {nfa.initial_states}")
    log.info(f"   Accepting states: {nfa.accepting_states}")
    log.info(f"   Transitions: {len(nfa.transitions)}")

    # Display quantifier information
    if hasattr(nfa, 'qprefix') and nfa.qprefix:
        log.info(f"\n   Quantifier Prefix:")
        for i, quant in enumerate(nfa.qprefix.quantifiers):
            log.info(f"     {i+1}. {quant.quantifier.name} {quant.variable}:{quant.var_type}")
    else:
        log.info(f"\n   No quantifier prefix (unquantified formula)")

    # Display transition details
    log.info(f"\n   Transition Details:")
    for trans in nfa.transitions:
        log.info(f"     {trans.from_state} --[{trans.guard}]--> {trans.to_state}")

    # Visualize the NFA
    log.info("\n3. Generating visualization...")
    try:
        visualize_nfa_graphviz(nfa, output_file="nfa_hierarchical_test", view=True)
        log.info("   Visualization saved to 'nfa_hierarchical_test.pdf'")
    except Exception as e:
        log.error(f"   Failed to visualize: {e}")
        import traceback
        traceback.print_exc()

    log.info("\n" + "=" * 80)
    log.info("Done!")
    log.info("=" * 80)

    return nfa


if __name__ == "__main__":
    nfa = visualize_nfa()
