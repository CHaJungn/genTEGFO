from ..utils.config import ConfigHandler
from .execute_rule import execute_rule_policy


def execute_policy(domain, problem, policy, config=None):
    if not config:
        config = ConfigHandler()
    return execute_rule_policy(domain, problem, policy, config)
