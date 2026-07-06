"""
Lifted policy rules with first-order variables and aggregate features.

A lifted rule maps a conjunction of first-order predicates (with variables)
and aggregate numerical conditions to an action schema with variable parameters.
At execution time, variables are unified with concrete objects via constraint
satisfaction, and aggregate conditions are evaluated.

Example rule for elevators:
    at_nfa_q0(?p), origin(?p, ?f), lift-at(?f)  →  board(?f, ?p)

Example with aggregate feature:
    count(on(?x, ?y)) < count(blocks), clear(?a1)  →  stack(?a0, ?a1)
"""

from dataclasses import dataclass, field
from typing import Optional, Union


@dataclass(frozen=True)
class LiftedAtom:
    """A predicate applied to variables or constants.

    Examples:
        LiftedAtom("origin", ("?p", "?f"))     — origin(?p, ?f)
        LiftedAtom("lift-at", ("?f",))         — lift-at(?f)
        LiftedAtom("at_nfa_q0", ("?p",))       — at_nfa_q0(?p)
    """
    predicate: str
    args: tuple[str, ...]

    def __repr__(self):
        if not self.args:
            return self.predicate
        return f"{self.predicate}({', '.join(self.args)})"


@dataclass(frozen=True)
class AggregateCondition:
    """An aggregate numerical condition for lifted rules.
    
    Examples:
        AggregateCondition("count", "on(?x, ?y)", "<", "count", "blocks")
        — count of on(?x, ?y) predicates < count of blocks
        
        AggregateCondition("count", "clear(?x)", ">", "constant", "0")
        — count of clear blocks > 0
    """
    left_type: str  # "count", "sum", "constant"
    left_pattern: str  # predicate pattern or constant value
    operator: str  # "<", ">", "<=", ">=", "==", "!="
    right_type: str  # "count", "sum", "constant"
    right_pattern: str  # predicate pattern or constant value
    
    def __repr__(self):
        return f"{self.left_type}({self.left_pattern}) {self.operator} {self.right_type}({self.right_pattern})"


@dataclass(frozen=True)
class LiftedRule:
    """An ordered policy rule with first-order conditions and an action schema.

    Attributes:
        body: Conjunction of lifted atoms that must all be satisfied.
        aggregate_conditions: Numerical aggregate conditions (e.g., count comparisons).
        action_schema: Name of the PDDL action schema (e.g., "board").
        action_params: Variable names for the action parameters, in order.
        existential_vars: Variables that are existentially quantified (not action parameters).
        priority: Lower = higher priority (tried first in decision list).
        description: Human-readable description of what this rule does.
        is_fallback: True if this rule was generated as a relaxed fallback
            (navigation/backtracking) rather than learned directly from a plan.
            Used by execution-time attribution to distinguish learned vs fallback steps.
    """
    body: frozenset[LiftedAtom]
    action_schema: str
    action_params: tuple[str, ...]
    existential_vars: frozenset[str] = frozenset()
    aggregate_conditions: frozenset[AggregateCondition] = frozenset()
    priority: int = 0
    description: str = ""
    is_fallback: bool = False

    def __repr__(self):
        parts = []
        if self.body:
            parts.append(", ".join(sorted(str(a) for a in self.body)))
        if self.aggregate_conditions:
            parts.append(", ".join(sorted(str(c) for c in self.aggregate_conditions)))
        body_str = ", ".join(parts)
        action_str = f"{self.action_schema}({', '.join(self.action_params)})"
        desc = f"  # {self.description}" if self.description else ""
        if self.existential_vars:
            exist_str = f"  [∃{', '.join(sorted(self.existential_vars))}]"
            return f"[{self.priority}] {body_str}  →  {action_str}{exist_str}{desc}"
        return f"[{self.priority}] {body_str}  →  {action_str}{desc}"

    @property
    def variables(self) -> set[str]:
        """All variables used in this rule (both body and action params)."""
        vs = set(self.action_params) | set(self.existential_vars)
        for atom in self.body:
            for arg in atom.args:
                if arg.startswith("?"):
                    vs.add(arg)
        # Aggregate conditions may also reference variables
        for cond in self.aggregate_conditions:
            # Extract variables from pattern strings like "on(?x, ?y)"
            for pattern in [cond.left_pattern, cond.right_pattern]:
                import re
                vars_in_pattern = re.findall(r'\?(\w+)', pattern)
                vs.update(f"?{v}" for v in vars_in_pattern)
        return vs

    @property
    def action_variables(self) -> set[str]:
        """Variables that must be grounded (action parameters, excluding constants)."""
        return {p for p in self.action_params if p.startswith("?")}

    @property
    def existential_variables(self) -> set[str]:
        """Variables that are existentially quantified."""
        return set(self.existential_vars)


@dataclass
class LiftedPolicy:
    """An ordered decision list of lifted rules.

    Rules are tried in priority order. The first rule whose body can be
    satisfied (i.e., a valid variable grounding exists) is fired.
    """
    rules: list[LiftedRule]
    description: str = ""

    def __repr__(self):
        header = f"LiftedPolicy ({len(self.rules)} rules)"
        if self.description:
            header += f": {self.description}"
        rules_str = "\n".join(f"  {r}" for r in sorted(self.rules, key=lambda r: r.priority))
        return f"{header}\n{rules_str}"

    def sorted_rules(self) -> list[LiftedRule]:
        """Return rules sorted by priority (lowest first)."""
        return sorted(self.rules, key=lambda r: r.priority)
