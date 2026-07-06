import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Set

log = logging.getLogger('genteg.ltl.parser')


'''
Boolean Expressions
-------------------

A BNF grammar for boolean expresions (BEXPR) is the following:

BEXPR ::= <fluent-term> | true | false
BEXPR ::= or(BEXPR,BEXPR) | and(BEXPR,BEXPR) | not(BEXPR)
BEXPR ::= all(VAR,BEXPR) | exists(VAR,BEXPR)

VAR ::= <lowercase string> 


Temporal Boolean Expressions (in extended prenex normal form (EPNF))
----------------------------

EPNF formulae are described by the following grammar

EPNF ::= all(VAR,EPNF) | exists(VAR,EPNF) | TBE

TBE ::= BEXPR | final
TBE ::= always(TBE) | eventually(TBE) | until(TBE,TBE) | 
        release(TBE,TBE) | next(TBE)
'''


class FormulaType(Enum):
    # Boolean operators
    TRUE = "TRUE"
    FALSE = "FALSE"
    OR = "OR"
    AND = "AND"
    NOT = "NOT"
    
    # Quantifiers
    FORALL = "ALL"      # all
    EXISTS = "EXISTS"    # exists
    
    # Temporal operators
    FINAL = "FINAL"     # final state in finite LTL
    EVENTUALLY = "EVENTUALLY"  # eventually
    GLOBALLY = "GLOBALLY"    # globally
    UNTIL = "UNTIL"     # until
    RELEASE = "RELEASE" # release
    NEXT = "NEXT"       # next
    
    # Terms
    FLUENT = "FLUENT"   # fluent-term

@dataclass
class Formula:
    type: FormulaType
    value: Optional[str] = None
    left: Optional['Formula'] = None
    right: Optional['Formula'] = None
    variables: List[str]= None # type: ignore
    
    def __post_init__(self):
        if self.variables is None:
            self.variables = []
         # Ensure variables is always a list, not None
        assert self.variables is not None

    def __eq__(self, other):
        if isinstance(other, Formula):
            return (self.type == other.type and
                    self.value == other.value and
                    self.left == other.left and
                    self.right == other.right and
                    self.variables == other.variables)
        return False
    def __hash__(self):
        return hash((self.type, self.value, self.left, self.right, tuple(self.variables)))

    def __str__(self):
        if self.type == FormulaType.TRUE:
            return "True"
        elif self.type == FormulaType.FALSE:
            return "False"
        elif self.type == FormulaType.FLUENT:
            return f"{self.value}({','.join(self.variables)})"
        elif self.type == FormulaType.NEXT:
            return f"X({self.right})"
        elif self.type == FormulaType.GLOBALLY:
            return f"G({self.right})"
        elif self.type == FormulaType.EVENTUALLY:
            return f"F({self.right})"
        elif self.type == FormulaType.FORALL:
            return f"forall({self.value}, {self.right})"
        elif self.type == FormulaType.EXISTS:
            return f"exists({self.value}, {self.right})"
        elif self.type in [FormulaType.UNTIL, FormulaType.RELEASE, FormulaType.OR, FormulaType.AND]:
            op = self.type.name.lower()
            left_str = str(self.left) if self.left else ""
            right_str = str(self.right) if self.right else ""
            return f"{op}({left_str}, {right_str})"
        elif self.type == FormulaType.NOT:
            return f"not({self.right})"
        elif self.type == FormulaType.FINAL:
            return f"final"
        return "Unknown Formula"


class Parser:
    def __init__(self):
        self.pos = 0
        self.formula = ""
        # Mapping of operator names to their types
        self.operators = {
            'and': FormulaType.AND,
            'or': FormulaType.OR,
            'not': FormulaType.NOT,
            # Temporal operators
            'x': FormulaType.NEXT,
            'next': FormulaType.NEXT,
            'g': FormulaType.GLOBALLY,
            'globally': FormulaType.GLOBALLY,
            'f': FormulaType.EVENTUALLY,
            'eventually': FormulaType.EVENTUALLY,
            'until': FormulaType.UNTIL,
            'release': FormulaType.RELEASE,
            'final': FormulaType.FINAL,

            # Quantifiers
            'forall': FormulaType.FORALL,
            'exists': FormulaType.EXISTS
        }

    

    def _parse_tbe(self) -> Formula:
        """Parse Temporal Boolean Expression"""
        next_token = self._peek().lower()

        # Handle parenthesized expressions
        if next_token == "(":
            self._consume("(")
            formula = self._parse_formula()
            if not self._consume(")"):
                raise SyntaxError("Expected ')'")
            return formula
            
        # Handle BEXPR
        if next_token in ['true', 'false', 'not', 'or', 'and', 'all', 'exists'] or self._is_fluent(next_token):
            return self._parse_bexpr()
            
        # Handle final
        if next_token == 'final':
            self._consume('final')
            return Formula(type=FormulaType.FINAL)
            
        # Handle temporal operators
        if next_token in ['globally', 'eventually', 'next', "g", "f", "x"]:
            return self._parse_unary_temporal()

        elif next_token in ['until', 'release']:
            return self._parse_binary_temporal()
            
        raise SyntaxError(f"Unexpected token in TBE: {next_token}")
    
    def _parse_bexpr(self) -> Formula:
        """Parse Boolean Expression"""
        next_token = self._peek().lower()

        # Handle constants
        if next_token == "true":
            self._consume("true")
            return Formula(type=FormulaType.TRUE)
        elif next_token == "false":
            self._consume("false")
            return Formula(type=FormulaType.FALSE)

        # Handle fluent-term
        if self._is_fluent(next_token):
            return self._parse_fluent()
            
        # Handle boolean operators
        if next_token in ['or', 'and']:
            return self._parse_binary_operator(self.operators[next_token])
        elif next_token == 'not':
            return self._parse_negation()
            
        # Handle quantifiers in BEXPR
        if next_token in ['all', 'exists']:
            return self._parse_quantifier(self.operators[next_token])
            

            
        raise SyntaxError(f"Unexpected token in BEXPR: {next_token}")
    
    def _parse_fluent(self) -> Formula:
        """Parse fluent-term (similar to predicate)"""
        fluent_name = self._consume_token()

        # Check for opening parenthesis
        if not self._consume("("):
            # No parenthesis - this is a nullary predicate (e.g., handempty)
            return Formula(
                type=FormulaType.FLUENT,
                value=fluent_name,
                variables=[]  # Empty arguments for nullary predicates
            )

        # Parse arguments (predicate with parameters)
        args = []

        # Check for empty argument list: predicate()
        if self._peek() == ")":
            self._consume(")")
            return Formula(
                type=FormulaType.FLUENT,
                value=fluent_name,
                variables=[]
            )

        # Parse non-empty argument list
        while True:
            arg = self._consume_token()
            args.append(arg)

            next_token = self._peek()
            if next_token == ")":
                self._consume(")")
                break
            elif next_token == ",":
                self._consume(",")
            else:
                raise SyntaxError(f"Expected ',' or ')' in fluent {fluent_name}")

        return Formula(
            type=FormulaType.FLUENT,
            value=fluent_name,
            variables=args
        )
    
    def _is_fluent(self, token: str) -> bool:
        """Check if token could be a fluent-term (predicate)"""
        # First check if token is a known operator - if it is, it's not a fluent
        if token.lower() in self.operators:
            return False

        remaining = self.formula[self.pos:].strip()
        if not remaining:
            return False

        # Check if token is a valid identifier
        # PDDL predicates can contain hyphens (e.g., passenger-at, lift-at)
        is_valid_name = re.match(r'^[a-zA-Z_][a-zA-Z0-9_-]*$', token)

        if not is_valid_name:
            return False

        # Look ahead for opening parenthesis
        remaining = self.formula[self.pos + len(token) + 1:].lstrip()
        has_parenthesis = remaining.startswith('(')

        # Accept both:
        # 1. Predicates with arguments: predicate(x, y)
        # 2. Nullary predicates without parentheses: handempty
        # But only if followed by operator, comma, parenthesis, or end of string
        if has_parenthesis:
            return True

        # For nullary predicates, check that next token is not another identifier
        # (to avoid treating "foo bar" as two separate fluents)
        if remaining and remaining[0].isalpha():
            return False

        return True

   
    
    def _parse_binary_temporal(self) -> Formula:
        """Parse binary temporal operators (until, release)"""
        return self._parse_binary_operator(self.operators[self._peek().lower()])

    
    
    def _preprocess(self, formula: str) -> str:
        """Preprocess the formula string to standardize format"""
        # First add spaces around operators and parentheses
        operators_pattern = r'(?<![-])\b(true|false|until|release|next|globally|eventually|g|f|x|and|or|not|forall|exists|final)\b(?![-])'
        formula = re.sub(operators_pattern, r' \1 ', formula, flags=re.IGNORECASE)
        
        # Add spaces around parentheses and commas
        formula = re.sub(r'([,()])', r' \1 ', formula)
        
        # Collapse multiple spaces into single space
        formula = re.sub(r'\s+', ' ', formula)
        return formula.strip()
    
    def _skip_whitespace(self):
        """Skip whitespace characters at current position"""
        while self.pos < len(self.formula) and self.formula[self.pos].isspace():
            self.pos += 1

    def _consume(self, expected: str) -> bool:
        """Try to consume an expected token"""
        self._skip_whitespace()
        words = self.formula[self.pos:].split()
        if not words or words[0].lower() != expected.lower():
            return False
        self.pos += len(words[0])
        self._skip_whitespace()
        return True

    def _peek(self) -> str:
        """Look at the next token without consuming it"""
        self._skip_whitespace()
        words = self.formula[self.pos:].split()
        return words[0] if words else ""

    def _consume_token(self) -> str:
        """Consume and return the next token"""
        self._skip_whitespace()
        words = self.formula[self.pos:].split()
        if not words:
            return ""
        token = words[0]
        self.pos += len(token)
        self._skip_whitespace()
        return token

    def _parse_formula(self) -> Formula:
        """Parse a formula, which could be quantified or unquantified"""
        next_token = self._peek().lower()
        
        # Handle quantifiers
        if next_token == "forall":
            return self._parse_quantifier(FormulaType.FORALL)
        elif next_token == "exists":
            return self._parse_quantifier(FormulaType.EXISTS)
            
        # If no quantifiers, parse TBE
        return self._parse_tbe()
    
    def _parse_unary_temporal(self) -> Formula:
        """Parse unary temporal operators (X, G, F)"""
        op_token = self._peek().lower()
        op_type = self.operators[op_token]
        self.pos += len(op_token) + 1
        
        if not self._consume("("):
            raise SyntaxError(f"Expected '(' after {op_token}")
        
        subformula = self._parse_formula()
        
        if not self._consume(")"):
            raise SyntaxError(f"Expected ')' at end of {op_token} formula")
        
        return Formula(type=op_type, right=subformula)
    
    def _parse_quantifier(self, quantifier_type: FormulaType) -> Formula:
        """Parse a quantified formula like forall(x, ...) or forall(x:type, ...)"""
        self._consume(quantifier_type.name.lower())

        if not self._consume("("):
            raise SyntaxError(f"Expected '(' after {quantifier_type.name.lower()}")

        # Parse variable (possibly with type annotation like "x:block" or "x :block")
        var_token = self._consume_token()

        # Check if next token is a type annotation (starts with :)
        next_tok = self._peek()
        if next_tok.startswith(':'):
            # Type annotation is a separate token like ":block"
            type_token = self._consume_token()
            var_type = type_token[1:]  # Remove leading ':'
            var_name = var_token
            var = f"{var_name}:{var_type}"
        elif ':' in var_token:
            # Type annotation is in the same token like "x:block"
            parts = var_token.split(':', 1)
            var_name = parts[0].strip()
            var_type = parts[1].strip()
            var = f"{var_name}:{var_type}"
        else:
            # No type annotation
            var_name = var_token
            var = var_token

        # Validate variable name
        if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', var_name):
            raise SyntaxError(f"Invalid variable name: {var_name}")

        if not self._consume(","):
            raise SyntaxError("Expected ',' after variable in quantifier")

        # Parse the subformula
        subformula = self._parse_formula()

        if not self._consume(")"):
            raise SyntaxError(f"Expected ')' at end of {quantifier_type.name.lower()} formula")

        return Formula(
            type=quantifier_type,
            value=var,
            right=subformula,
            variables=[var]
        )
    
    def _parse_negation(self) -> Formula:
        """Parse not operator"""
        self._consume("not")
        if not self._consume("("):
            raise SyntaxError("Expected '(' after not")
        
        subformula = self._parse_formula()
        
        if not self._consume(")"):
            raise SyntaxError("Expected ')' at end of not")
        
        return Formula(type=FormulaType.NOT, right=subformula)
    
    def _parse_binary_operator(self, operator_type: FormulaType) -> Formula:
        """Parse binary operators like until, release, and, or"""
        self._consume(operator_type.name.lower())

        if not self._consume("("):
            raise SyntaxError(f"Expected '(' after {operator_type.name.lower()}")
        
        left = self._parse_formula()
        
        if not self._consume(","):
            raise SyntaxError(f"Expected ',' in {operator_type.name.lower()}")
        
        right = self._parse_formula()
        
        if not self._consume(")"):
            raise SyntaxError(f"Expected ')' at end of {operator_type.name.lower()}")
        
        return Formula(type=operator_type, left=left, right=right)
    
    def parse(self, formula: str) -> Formula:
        """Parse a string representation of an LTL formula"""
        self.formula = self._preprocess(formula)
        self.pos = 0
        return self._parse_formula()
    

def _check_epnf(formula: Formula, path: str = "") -> tuple[bool, str]:
    """
    Check if a formula is in Extended Prenex Normal Form (EPNF).
    
    EPNF requires all quantifiers to be at the outermost level.
    Quantifiers inside temporal operators (F, G, X, U, R) are NOT allowed.
    
    Returns:
        (is_valid, error_message) - empty message if valid
    """
    temporal_ops = {FormulaType.EVENTUALLY, FormulaType.GLOBALLY, FormulaType.NEXT,
                    FormulaType.UNTIL, FormulaType.RELEASE}
    quantifier_ops = {FormulaType.FORALL, FormulaType.EXISTS}
    
    def check_recursive(f: Formula, inside_temporal: bool = False) -> tuple[bool, str]:
        if f is None:
            return True, ""
        
        # Check if we're entering a temporal operator
        new_inside_temporal = inside_temporal or f.type in temporal_ops
        
        # If inside temporal and we see a quantifier, that's invalid
        if inside_temporal and f.type in quantifier_ops:
            quantifier_name = "forall" if f.type == FormulaType.FORALL else "exists"
            var = f.value if f.value else "?"
            return False, f"EPNF violation: {quantifier_name}({var}, ...) inside temporal operator. " \
                        f"All quantifiers must be at the outermost level. " \
                        f"Formula: {formula}"
        
        # Recursively check children
        if f.type in temporal_ops:
            # For temporal operators, check the operand(s)
            if f.right:
                valid, msg = check_recursive(f.right, True)
                if not valid:
                    return False, msg
            if f.left:
                valid, msg = check_recursive(f.left, True)
                if not valid:
                    return False, msg
        elif f.type in quantifier_ops:
            # For quantifiers, continue checking the body (still at outer level)
            if f.right:
                valid, msg = check_recursive(f.right, False)
                if not valid:
                    return False, msg
        else:
            # For other operators, check children with current temporal status
            if f.left:
                valid, msg = check_recursive(f.left, inside_temporal)
                if not valid:
                    return False, msg
            if f.right:
                valid, msg = check_recursive(f.right, inside_temporal)
                if not valid:
                    return False, msg
        
        return True, ""
    
    return check_recursive(formula, False)


def parse_ltl(formula_str: str, enforce_epnf: bool = True) -> Formula:
    """
    Parse an LTL formula string.
    
    Args:
        formula_str: The LTL formula to parse
        enforce_epnf: If True (default), raise ValueError for non-EPNF formulas
    
    Returns:
        Parsed Formula object
    
    Raises:
        ValueError: If enforce_epnf=True and formula is not in EPNF
    """
    parser = Parser()
    formula = parser.parse(formula_str)
    
    if enforce_epnf:
        is_epnf, error_msg = _check_epnf(formula)
        if not is_epnf:
            raise ValueError(f"Formula not in EPNF: {formula_str}\n{error_msg}")
    
    return formula

if __name__ == "__main__":
    # Test cases for the extended operators
    test_formulas = [
        "forall(x, until(True, (onTable(x))))",
        "next (onTable(x))",
        "G(not(empty(x)))",
        "F(holds(robot, x))",
        "exists(x, G(onTable(x)))",
        "forall(x, F(G(safe(x))))",
        "and (onTable(b),onTable(c))",
        "until(True, onTable(x))"
    ]
    
    for formula_str in test_formulas:
        log.info("Parsing: %s", formula_str)
        formula = parse_ltl(formula_str)
        log.info("Parsed as: %s, type: %s", formula, formula.type)