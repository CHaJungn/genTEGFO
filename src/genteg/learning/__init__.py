"""Feature generation and policy learning."""

# Avoid circular imports - import only basics at module level
from .features import FeaturePool
from .solver import Solver

# Other imports available but not loaded automatically  
# Use: from genteg.learning.iterative_solver import find_policy_iteratively

__all__ = ['FeaturePool', 'Solver']
