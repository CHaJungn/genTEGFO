"""
Quantifier Prefix (QPrefix): Stores quantifier information from FOLTL formulas.

This module provides data structures to track quantified variables and their types
for use in goal checking and state augmentation.
"""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional


class QuantifierType(Enum):
    """Type of quantifier."""
    FORALL = "forall"
    EXISTS = "exists"


@dataclass(frozen=True)
class QuantifiedVariable:
    """
    A single quantified variable.

    Attributes:
        quantifier: Type of quantifier (forall/exists)
        variable: Variable name (e.g., 'x', 'y')
        var_type: PDDL type of the variable (e.g., 'block', 'location')
    """
    quantifier: QuantifierType
    variable: str
    var_type: Optional[str] = None

    def __str__(self) -> str:
        type_str = f": {self.var_type}" if self.var_type else ""
        return f"{self.quantifier.value}({self.variable}{type_str})"


@dataclass
class QPrefix:
    """
    Quantifier Prefix: sequence of quantified variables from FOLTL formula.

    Example:
        forall x: block. exists y: location. φ(x, y)

        QPrefix would contain:
        - QuantifiedVariable(FORALL, 'x', 'block')
        - QuantifiedVariable(EXISTS, 'y', 'location')

    Attributes:
        quantifiers: Ordered list of quantified variables
    """
    quantifiers: List[QuantifiedVariable]

    def __init__(self, quantifiers: Optional[List[QuantifiedVariable]] = None):
        self.quantifiers = quantifiers if quantifiers else []

    def add_quantifier(
        self,
        quantifier_type: QuantifierType,
        variable: str,
        var_type: Optional[str] = None
    ) -> None:
        """Add a quantified variable to the prefix."""
        self.quantifiers.append(
            QuantifiedVariable(quantifier_type, variable, var_type)
        )

    def get_variable_names(self) -> List[str]:
        """Get list of all quantified variable names."""
        return [q.variable for q in self.quantifiers]

    def get_forall_variables(self) -> List[QuantifiedVariable]:
        """Get all universally quantified variables."""
        return [q for q in self.quantifiers if q.quantifier == QuantifierType.FORALL]

    def get_exists_variables(self) -> List[QuantifiedVariable]:
        """Get all existentially quantified variables."""
        return [q for q in self.quantifiers if q.quantifier == QuantifierType.EXISTS]

    def is_empty(self) -> bool:
        """Check if prefix has no quantifiers."""
        return len(self.quantifiers) == 0

    def __str__(self) -> str:
        if not self.quantifiers:
            return "QPrefix(empty)"
        qvars = ", ".join(str(q) for q in self.quantifiers)
        return f"QPrefix({qvars})"

    def __repr__(self) -> str:
        return str(self)


def strip_quantifiers_from_formula(formula):
    """
    Extract quantifier prefix and return the quantifier-free inner formula.

    Args:
        formula: Formula object from ltl_parse (may have quantifiers)

    Returns:
        Tuple of (QPrefix, quantifier_free_formula)

    Example:
        Input: forall(x, until(true, onTable(x)))
        Returns: (QPrefix([forall x]), until(true, onTable(x)))
    """
    from .parser import Formula, FormulaType

    qprefix = QPrefix()
    current_formula = formula

    # Strip quantifiers from the outside in
    while current_formula.type in [FormulaType.FORALL, FormulaType.EXISTS]:
        if current_formula.type == FormulaType.FORALL:
            if current_formula.variables:
                for var in current_formula.variables:
                    if ':' in var:
                        var_name, var_type = var.split(':', 1)
                        qprefix.add_quantifier(
                            QuantifierType.FORALL,
                            var_name.strip(),
                            var_type.strip()
                        )
                    else:
                        qprefix.add_quantifier(QuantifierType.FORALL, var, None)

        elif current_formula.type == FormulaType.EXISTS:
            if current_formula.variables:
                for var in current_formula.variables:
                    if ':' in var:
                        var_name, var_type = var.split(':', 1)
                        qprefix.add_quantifier(
                            QuantifierType.EXISTS,
                            var_name.strip(),
                            var_type.strip()
                        )
                    else:
                        qprefix.add_quantifier(QuantifierType.EXISTS, var, None)

        # Move to inner formula
        if current_formula.right:
            current_formula = current_formula.right
        else:
            break

    return qprefix, current_formula
