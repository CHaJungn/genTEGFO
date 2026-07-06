"""Goal tracking and augmented automaton construction."""

from .hierarchical import (
    BindingContext, BindingNode, HierarchicalTrackingStructure, InequalityConstraint,
    build_binding_tree, check_goal_recursive, progress_binding_tree, create_hierarchical_structure
)
from .automaton import AugmentedAutomaton, AugmentedStateNode

__all__ = [
    'BindingContext', 'BindingNode', 'HierarchicalTrackingStructure', 'InequalityConstraint',
    'build_binding_tree', 'check_goal_recursive', 'progress_binding_tree', 'create_hierarchical_structure',
    'AugmentedAutomaton', 'AugmentedStateNode',
]
