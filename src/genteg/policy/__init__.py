"""Policy generation and execution."""

# Avoid circular imports - import only types at module level
from .types import PolicyType

# Other imports available but not loaded automatically
# Use: from genteg.policy.rule import Policy
# Use: from genteg.policy.execute_rule import execute_rule_policy

__all__ = ['PolicyType']
