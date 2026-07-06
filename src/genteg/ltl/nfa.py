import collections
from typing import Dict, Set, List, Tuple, Optional, Union, FrozenSet
from dataclasses import dataclass, field

from .parser import Formula, FormulaType

@dataclass
class NFATransition:
    from_state: str
    to_state: str
    guard: str  # Propositional formula

@dataclass
class NFAState:
    name: str
    is_initial: bool = False
    is_accepting: bool = False
    labels: List[Formula] = field(default_factory=list)

class NFA:
    def __init__(self, initial_states: Optional[List[str]] = None):
        self.states: Dict[str, NFAState] = {}
        self.transitions: List[NFATransition] = []
        # Keep track of intended initial states passed during construction
        self._pending_initial_states = set(initial_states) if initial_states else set()
        self.initial_state: Optional[str] = None # Legacy single initial state
        
        # Computed properties for sink analysis
        self.universal_sinks: FrozenSet[str] = frozenset()
        self.reject_sinks: FrozenSet[str] = frozenset()
        self.canonical_universal_sink: Optional[str] = None

    @property
    def initial_states(self) -> List[str]:
        return [name for name, state in self.states.items() if state.is_initial]
    
    @property
    def accepting_states(self) -> List[str]:
        return [name for name, state in self.states.items() if state.is_accepting]

    def is_accepting_state(self, state_name: str) -> bool:
        return state_name in self.states and self.states[state_name].is_accepting

    def create_state_predicate(self, state_name: str) -> str:
        """Create a predicate string representing being in this NFA state."""
        return f"at_nfa_{state_name}"

    def add_state(self, name_or_state: Union[str, NFAState], is_initial: bool = False, is_accepting: bool = False):
        """
        Add a state to the NFA.
        Args:
            name_or_state: Either a state name (str) or an NFAState object.
            is_initial: (If name passed) Whether state is initial.
            is_accepting: (If name passed) Whether state is accepting.
        """
        if isinstance(name_or_state, NFAState):
            state = name_or_state
            # Check if this state was marked as initial during NFA init
            if state.name in self._pending_initial_states:
                state.is_initial = True
            self.states[state.name] = state
            
            # Update legacy initial_state pointer if this is initial
            if state.is_initial and self.initial_state is None:
                self.initial_state = state.name
                
        else:
            name = name_or_state
            # Check pending initials
            if name in self._pending_initial_states:
                is_initial = True
                
            if name not in self.states:
                self.states[name] = NFAState(name, is_initial, is_accepting)
            else:
                # Update existing state properties if needed
                if is_initial: self.states[name].is_initial = True
                if is_accepting: self.states[name].is_accepting = True
            
            if is_initial and self.initial_state is None:
                self.initial_state = name

    def add_transition(self, from_state: str, to_state: str, guard: Optional[str] = "true"):
        self.transitions.append(NFATransition(from_state, to_state, guard))

    def get_successors(self, state_name: str) -> List[str]:
        return [t.to_state for t in self.transitions if t.from_state == state_name]

    def analyze_sinks(self):
        """
        Identify Universal Sinks (Always Accepting).
        A universal sink is an accepting state with no outgoing transitions.
        Populates self.universal_sinks and self.canonical_universal_sink.
        """
        # Find states with no outgoing transitions
        nfa_states_with_no_outgoing_edges = {name for name in self.states if not self.get_successors(name)}

        # Universal sinks are accepting states with no outgoing transitions
        self.universal_sinks = frozenset(
            name for name in nfa_states_with_no_outgoing_edges
            if self.states[name].is_accepting
        )

        # Pick the lexicographically smallest state name as the canonical one
        if self.universal_sinks:
            self.canonical_universal_sink = min(self.universal_sinks)

    def __str__(self):
        s = "NFA:\n"
        s += "States:\n"
        for name, state in self.states.items():
            s += f"  {name} (Init: {state.is_initial}, Acc: {state.is_accepting})\n"
            for label in state.labels:
                s += f"    Label: {label}\n"
        s += "Transitions:\n"
        for t in self.transitions:
            s += f"  {t.from_state} -> {t.to_state} [{t.guard}]\n"
        return s
