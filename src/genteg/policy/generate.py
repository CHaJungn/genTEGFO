from typing import Any

from .generate_rule import generate_rule_policy
from .types import PolicyType
from .rule import Policy


def generate_policy(solution: dict[str, Any], policy_type: PolicyType = PolicyType.EXACT) -> Policy:
    return generate_rule_policy(solution, policy_type)
