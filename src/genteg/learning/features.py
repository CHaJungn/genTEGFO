import itertools
import logging
from typing import Collection, Mapping, Optional, Any

import dlplan.core
import dlplan.generator as dlplan_gen
from dlplan.core import Atom, Boolean, InstanceInfo, Numerical, SyntacticElementFactory, VocabularyInfo
from pddl.action import Action
from pddl.core import Domain, Formula, Problem
from pddl.logic import Predicate

from ..planning.grounding import ground, ground_domain_predicates
from ..planning.state import (
    Alive,
    State,
    StateSpaceGraph,
    StateSpaceNode,
    apply_effects,
    check_formula,
    generate_state_space,
)

type Feature = Boolean | Numerical

log = logging.getLogger("genteg.learning.features")

MAX_ACTION_PARAMETERS = 4


def get_aparam_predicate_name(i: int) -> str:
    return f"aparam{i}"


def get_aparam_predicate(i: int, param: str) -> Predicate:
    return Predicate(get_aparam_predicate_name(i), param)


def construct_vocabulary_info(domain: Domain, config: Mapping, nfa_predicates: Optional[set[tuple[str, int]]] = None, goal_constants: Optional[set[str]] = None) -> VocabularyInfo:
    """
    Construct vocabulary for DLPlan feature generation.

    Args:
        domain: PDDL domain
        config: Configuration mapping
        nfa_predicates: NFA state tracking predicates
        goal_constants: Set of goal constant names (e.g., {"room2"})

    Returns:
        VocabularyInfo for DLPlan
    """
    vocabulary = VocabularyInfo()
    for predicate in domain.predicates:
        assert f"{predicate.name}_G" not in [p.name for p in domain.predicates]
    for predicate in domain.predicates:
        vocabulary.add_predicate(predicate.name, predicate.arity)
        vocabulary.add_predicate(f"{predicate.name}_G", predicate.arity)
    max_arity = max([len(action.parameters) for action in domain.actions])
    if config["include_actions"] or config["include_action_params"]:
        for i in range(max_arity):
            # log.debug(f'Adding action parameter predicate {get_aparam_predicate_name(i)}')
            aparam_pred = get_aparam_predicate_name(i)
            assert aparam_pred not in [p.name for p in domain.predicates]
            vocabulary.add_predicate(aparam_pred, 1)

    # Add NFA state tracking predicates
    if nfa_predicates:
        for pred_name, arity in nfa_predicates:
            log.debug(f"Adding NFA predicate {pred_name} with arity {arity}")
            vocabulary.add_predicate(pred_name, arity)
            # Also add goal version
            vocabulary.add_predicate(f"{pred_name}_G", arity)

    # Add goal-location predicates
    # goal_location(obj) - marks objects that are goal locations
    # adjacent_to_goal(obj) - marks objects adjacent to goal locations
    if goal_constants:
        vocabulary.add_predicate("goal_location", 1)
        vocabulary.add_predicate("goal_location_G", 1)
        vocabulary.add_predicate("adjacent_to_goal", 1)
        vocabulary.add_predicate("adjacent_to_goal_G", 1)
        log.info(f"Added goal-location predicates for constants: {goal_constants}")

    for constant in domain.constants:
        vocabulary.add_constant(constant.name)
    return vocabulary


def _get_state_from_goal(goal_formula: Formula):
    states = apply_effects(set([frozenset()]), goal_formula)
    assert len(states) == 1, f"Goal formula must define a unique goal state, found {len(states)} states: {states}"
    state = next(iter(states))
    goal_state = {Predicate(f"{predicate.name}_G", *predicate.terms) for predicate in state}
    return goal_state


def construct_instance_info(
    vocabulary: VocabularyInfo, domain: Domain, problem: Problem, problem_id: int, config: Mapping,
    nfa_predicates: Optional[set[tuple[str, int]]] = None,
    goal_constants: Optional[set[str]] = None,
) -> tuple[InstanceInfo, dict[Predicate, Atom]]:
    instance = InstanceInfo(problem_id, vocabulary)
    map = dict()
    for object in problem.objects:
        instance.add_object(object.name)
    for predicate in ground_domain_predicates(domain, problem):
        map[predicate] = instance.add_atom(predicate.name, [str(t) for t in predicate.terms])
        goal_predicate = Predicate(f"{predicate.name}_G", *predicate.terms)
        map[goal_predicate] = instance.add_atom(goal_predicate.name, [str(t) for t in predicate.terms])
    if config["include_actions"]:
        for action in ground(domain, problem):
            for i, param in enumerate(action.parameters):
                map[get_aparam_predicate(i, param)] = instance.add_atom(get_aparam_predicate_name(i), [str(param)])
    if config["include_action_params"]:
        for action in ground(domain, problem):
            for i, param in enumerate(action.parameters):
                map[get_aparam_predicate(0, param)] = instance.add_atom(get_aparam_predicate_name(0), [str(param)])

    # Add NFA predicates for all objects
    if nfa_predicates:
        from pddl.logic import Constant
        import itertools
        for pred_name, arity in nfa_predicates:
            # Generate all combinations of objects for this arity
            if arity == 0:
                # Propositional predicate (no arguments)
                pred = Predicate(pred_name)
                map[pred] = instance.add_atom(pred_name, [])
                goal_pred = Predicate(f"{pred_name}_G")
                map[goal_pred] = instance.add_atom(f"{pred_name}_G", [])
            elif arity == 1:
                for obj in problem.objects:
                    pred = Predicate(pred_name, Constant(obj.name))
                    map[pred] = instance.add_atom(pred_name, [obj.name])
                    # Also add goal version
                    goal_pred = Predicate(f"{pred_name}_G", Constant(obj.name))
                    map[goal_pred] = instance.add_atom(f"{pred_name}_G", [obj.name])
            else:
                # For higher arities, enumerate all combinations of objects
                # Use itertools.product for Cartesian product (with replacement)
                log.debug(f"Enumerating {pred_name} with arity {arity} over {len(problem.objects)} objects")
                for obj_tuple in itertools.product(problem.objects, repeat=arity):
                    terms = tuple(Constant(obj.name) for obj in obj_tuple)
                    pred = Predicate(pred_name, *terms)
                    map[pred] = instance.add_atom(pred_name, [obj.name for obj in obj_tuple])
                    # Also add goal version
                    goal_pred = Predicate(f"{pred_name}_G", *terms)
                    map[goal_pred] = instance.add_atom(f"{pred_name}_G", [obj.name for obj in obj_tuple])

    # Add goal-location predicates
    if goal_constants:
        from pddl.logic import Constant
        # Build adjacency map from problem init
        adjacency = {}
        for pred in problem.init:
            if isinstance(pred, Predicate) and str(pred.name) == "adjacent":
                args = [str(t) for t in pred.terms]
                if len(args) == 2:
                    if args[0] not in adjacency:
                        adjacency[args[0]] = set()
                    adjacency[args[0]].add(args[1])

        # Add goal_location(obj) for each goal constant
        for gc in goal_constants:
            pred = Predicate("goal_location", Constant(gc))
            map[pred] = instance.add_atom("goal_location", [gc])
            goal_pred = Predicate("goal_location_G", Constant(gc))
            map[goal_pred] = instance.add_atom("goal_location_G", [gc])

            # Add adjacent_to_goal for objects adjacent to this goal constant
            for obj in problem.objects:
                obj_name = str(obj.name)
                if gc in adjacency.get(obj_name, set()):
                    pred = Predicate("adjacent_to_goal", Constant(obj_name))
                    map[pred] = instance.add_atom("adjacent_to_goal", [obj_name])
                    goal_pred = Predicate("adjacent_to_goal_G", Constant(obj_name))
                    map[goal_pred] = instance.add_atom("adjacent_to_goal_G", [obj_name])

    return instance, map


def get_goal_augmented_state(problem: Problem, state: State) -> State:
    return frozenset(state | _get_state_from_goal(problem.goal))


def get_param_augmented_state(problem: Problem, state: State, _, param: str, goal_constants: set[str] = None, adjacency: dict = None) -> State:
    augmented_state = set(get_goal_augmented_state(problem, state))
    augmented_state.add(get_aparam_predicate(0, param))  # Always use 0 as we do not need the index

    # Add goal-location predicates if provided
    if goal_constants and adjacency:
        from pddl.logic import Constant
        for gc in goal_constants:
            augmented_state.add(Predicate("goal_location", Constant(gc)))
            # Find objects adjacent to goal
            for obj in problem.objects:
                obj_name = str(obj.name)
                if gc in adjacency.get(obj_name, set()):
                    augmented_state.add(Predicate("adjacent_to_goal", Constant(obj_name)))

    # action_str = f'"{action.name}({",".join([str(p) for p in action.parameters])})"'
    # log.debug(f'Generated augmented state (action={action_str}): [{", ".join([str(p) for p in augmented_state])}]')
    return frozenset(augmented_state)


def get_action_augmented_state(problem: Problem, state: State, config: Mapping, action=Optional[Action]) -> State:
    assert not config["include_actions"] or action, "Action must be provided when including actions"
    augmented_state = get_goal_augmented_state(problem, state)
    if config["include_actions"]:
        param_atoms = {get_aparam_predicate(i, action.parameters[i]) for i, _ in enumerate(action.parameters)}
        augmented_state |= param_atoms
    action_str = f'"{action.name}({",".join([str(p) for p in action.parameters])})"' if action else "None"
    log.debug(f'Generated augmented state (action={action_str}): [{", ".join([str(p) for p in augmented_state])}]')
    return frozenset(augmented_state)


class FeaturePool:

    def __init__(
        self,
        domain: Domain,
        problems: Collection[Problem],
        config: Mapping,
        max_complexity: Optional[int] = None,
        all_generators: bool = False,
        selected_states: Optional[dict[str, set[State]]] = None,
        state_graphs: Optional[dict[str, Any]] = None,
        nfa_accepting_states: Optional[set[str]] = None,
        goal_constants: Optional[set[str]] = None,
    ):
        assert len({problem.name for problem in problems}) == len(problems), "Problem names must be unique."
        self.domain = domain
        self.problems = {problem.name: problem for problem in problems}
        self.config = config
        self.problem_name_to_id = {problem.name: i for i, problem in enumerate(problems)}
        self.goal_constants = goal_constants or set()

        # Extract NFA predicates from state graphs if provided
        nfa_predicates = set()
        if state_graphs:
            for graph in state_graphs.values():
                for node in graph.nodes.values():
                    for pred in node.state:
                        if isinstance(pred, Predicate):
                            pred_name = str(pred.name)
                            # Extract hierarchical NFA predicates (at_nfa_*)
                            if pred_name.startswith('at_nfa_'):
                                nfa_predicates.add((pred.name, len(pred.terms)))
                            # Extract per-object NFA predicates (nfa_at_*)
                            elif pred_name.startswith('nfa_at_'):
                                nfa_predicates.add((pred.name, len(pred.terms)))
                                log.info(f"Found per-object NFA predicate: {pred_name} with arity {len(pred.terms)}")

        log.info(f"Extracted NFA predicates for vocabulary: {nfa_predicates}")
        vocabulary = construct_vocabulary_info(domain, config, nfa_predicates=nfa_predicates, goal_constants=self.goal_constants)
        self.vocabulary = vocabulary
        log.debug(f"Constructed vocabulary: {vocabulary}")
        self.states: dict[State, dlplan.core.State] = dict()
        self.node_id_to_state_ids: dict[tuple[int, int], State] = dict()
        self.node_id_to_action_aug_state_ids: dict[tuple[int, int], dict[Action, State]] = dict()
        self.node_id_to_param_aug_state_ids: dict[tuple[int, int], dict[Action, list[State]]] = dict()
        self.state_id_to_node: dict[State, list[StateSpaceNode]] = dict()
        self.state_graphs = dict()
        self.instances: dict[str, InstanceInfo] = dict()
        self.mappings = dict()
        self.next_state_id = 0
        if not max_complexity:
            max_complexity = config["max_complexity"]
        for problem in problems:
            instance, mapping = construct_instance_info(
                vocabulary,
                domain,
                problem,
                self.problem_name_to_id[problem.name],
                config,
                nfa_predicates=nfa_predicates,
                goal_constants=self.goal_constants,
            )
            # Use provided state graph if available, otherwise generate one
            if state_graphs and problem.name in state_graphs:
                self.state_graphs[problem.name] = state_graphs[problem.name]
                log.info(f"Using provided state graph for {problem.name} with {len(state_graphs[problem.name].nodes)} nodes")
            else:
                self.state_graphs[problem.name] = generate_state_space(
                    domain,
                    problem,
                    selected_states=(selected_states.get(problem.name, None) if selected_states else None),
                )
            self.instances[problem.name] = instance
            self.mappings[problem.name] = mapping
            for node in self.state_graphs[problem.name].nodes.values():
                if config["include_actions"]:
                    self.node_to_action_augmented_state(problem, node)
                elif config["include_action_params"]:
                    self.node_to_param_augmented_state(problem, node)
                if config["include_pristine_states"]:
                    self.node_to_state(problem, node)

        # Aggregate param-augmented states for DLPlan feature generation
        if config["include_action_params"]:
            for problem in problems:
                # Build adjacency map for this problem
                adjacency = {}
                for pred in problem.init:
                    if isinstance(pred, Predicate) and str(pred.name) == "adjacent":
                        args = [str(t) for t in pred.terms]
                        if len(args) == 2:
                            if args[0] not in adjacency:
                                adjacency[args[0]] = set()
                            adjacency[args[0]].add(args[1])

                for node in self.state_graphs[problem.name].nodes.values():
                    for action, aug_states in self.node_id_to_param_aug_state_ids.get(
                        (self.problem_name_to_id[problem.name], node.id), {}
                    ).items():
                        for aug_state in aug_states:
                            # Add goal-location predicates
                            if self.goal_constants:
                                aug_state = self._add_goal_location_preds(aug_state, problem, adjacency)
                            
                            if aug_state not in self.states:
                                state_id = self.next_state_id
                                self.next_state_id += 1
                                self.states[aug_state] = dlplan.core.State(
                                    state_id,
                                    self.instances[problem.name],
                                    [self.mappings[problem.name][fact] for fact in aug_state],
                                )

        factory = SyntacticElementFactory(vocabulary)
        if config.get("preset_features", None):
            booleans = [factory.parse_boolean(f) for f in config["preset_features"].get("booleans", [])]
            numericals = [factory.parse_numerical(f) for f in config["preset_features"].get("numericals", [])]
            concepts = [factory.parse_concept(c) for c in config["preset_features"].get("concepts", [])]
            roles = [factory.parse_role(r) for r in config["preset_features"].get("roles", [])]
        else:
            if all_generators:
                feature_generator_kwargs = config["unrestricted_feature_generator"]
            else:
                feature_generator_kwargs = config["feature_generator"]
            booleans, numericals, concepts, roles = dlplan_gen.generate_features(
                factory,
                list(self.states.values()),
                *5 * [max_complexity],
                3600,
                10000,
                **feature_generator_kwargs,
            )
        self.features = {}
        self.concepts = {}
        self.roles = {}
        if config["include_boolean_features"]:
            for feature in booleans:
                self.features[str(feature)] = feature
        if config["include_numerical_features"]:
            for feature in numericals:
                self.features[str(feature)] = feature
        if config["include_concepts"]:
            self.concepts = {str(concept): concept for concept in concepts}
        if config["include_roles"]:
            self.roles = {str(role): role for role in roles}

        # Generate explicit aparam0-based concepts for action-parameter discrimination
        log.info(f"Config check: include_action_params={config.get('include_action_params', 'NOT SET')}, include_concepts={config.get('include_concepts', 'NOT SET')}, essential_aparam_features={config.get('essential_aparam_features', 'NOT SET')}")
        if config["include_action_params"] and (config["include_concepts"] or config.get("essential_aparam_features", False)):
            log.info("Generating aparam0-based concepts for action-parameter discrimination...")
            aparam_concepts = self._generate_aparam_concepts(factory, domain)
            log.info(f"Generated {len(aparam_concepts)} aparam concepts")
            for concept_str, concept in aparam_concepts.items():
                if concept_str not in self.concepts:
                    self.concepts[concept_str] = concept
                    log.debug(f"Added aparam concept: {concept_str}")

            # Generate boolean and numerical features from aparam concepts
            if config["include_boolean_features"]:
                bool_count = 0
                for concept_str, concept in aparam_concepts.items():
                    try:
                        # b_empty(concept) - checks if any action param satisfies the concept
                        bool_str = f"b_empty({concept_str})"
                        bool_feat = factory.parse_boolean(bool_str)
                        self.features[bool_str] = bool_feat
                        bool_count += 1
                    except Exception as e:
                        log.debug(f"Failed to create aparam boolean feature for {concept_str}: {e}")
                log.info(f"Added {bool_count} aparam-based boolean features")

            if config["include_numerical_features"]:
                num_count = 0
                for concept_str, concept in aparam_concepts.items():
                    try:
                        # n_count(concept) - counts action params satisfying the concept
                        num_str = f"n_count({concept_str})"
                        num_feat = factory.parse_numerical(num_str)
                        self.features[num_str] = num_feat
                        num_count += 1
                    except Exception as e:
                        log.debug(f"Failed to create aparam numerical feature for {concept_str}: {e}")
                log.info(f"Added {num_count} aparam-based numerical features")

            log.info(f"Generated {len(self.features)} total features including aparam-based features")

        log.debug(f'generated concepts: {", ".join(self.concepts.keys())}')
        log.debug(f'generated roles: {", ".join(self.roles.keys())}')
        log.debug(f'generated features: {", ".join(self.features.keys())}')

    def _add_goal_location_preds(self, state: State, problem: Problem, adjacency: dict) -> State:
        """Add goal_location and adjacent_to_goal predicates to a state."""
        from pddl.logic import Constant
        extra_preds = set()
        
        for gc in self.goal_constants:
            # Add goal_location(gc)
            extra_preds.add(Predicate("goal_location", Constant(gc)))
            
            # Find objects adjacent to goal and add adjacent_to_goal
            for obj in problem.objects:
                obj_name = str(obj.name)
                if gc in adjacency.get(obj_name, set()):
                    extra_preds.add(Predicate("adjacent_to_goal", Constant(obj_name)))
        
        return frozenset(state | extra_preds)

    def _generate_aparam_concepts(self, factory: SyntacticElementFactory, domain: Domain) -> dict[str, Any]:
        """Generate concepts using aparam0 to identify action parameters with specific properties.

        aparam0 is a unary predicate marking the action parameter. We create
        concepts like c_and(c_primitive(aparam0,0), c_primitive(served,0)) to
        represent "objects that are both the action parameter and served".

        If config['targeted_action_params'] is set, only the specified predicate
        combinations are generated to limit memory usage.
        """
        aparam_concepts = {}
        aparam_pred = get_aparam_predicate_name(0)  # "aparam0"

        # Check if targeted action params are configured
        targeted_config = self.config.get("targeted_action_params", None)

        # Mode 1: Essential action-parameter features (minimal approach)
        if self.config.get("essential_aparam_features", False):
            log.info("Using essential action-parameter features")
            
            # Try different predicates that indicate "served/delivered" status
            # Order matters: try domain-specific ones first
            candidate_preds = ['served', 'in', 'boarded', 'at_destination']
            
            # Find which predicates actually exist in the domain (any arity)
            domain_preds_by_arity = {}
            for p in domain.predicates:
                if p.arity not in domain_preds_by_arity:
                    domain_preds_by_arity[p.arity] = set()
                domain_preds_by_arity[p.arity].add(p.name)
            
            log.info(f"Domain predicates by arity: {dict((k, sorted(v)) for k, v in domain_preds_by_arity.items())}")
            
            # Use the first candidate that exists (any arity)
            target_pred = None
            target_arity = None
            for pred in candidate_preds:
                for arity, preds in domain_preds_by_arity.items():
                    if pred in preds:
                        target_pred = pred
                        target_arity = arity
                        log.info(f"Using essential predicate: {target_pred} (arity {target_arity})")
                        break
                if target_pred:
                    break
            
            if target_pred:
                # For unary predicates, use c_primitive directly
                # For binary predicates, use c_some with r_primitive to project
                if target_arity == 1:
                    essential_concepts = [
                        f"c_and(c_primitive({aparam_pred},0),c_primitive({target_pred},0))",
                        f"c_and(c_primitive({aparam_pred},0),c_not(c_primitive({target_pred},0)))"
                    ]
                else:
                    # For binary predicates like 'in', use c_some to check if aparam0 has any 'in' relation
                    # c_some(r_primitive(in,0,1), c_primitive(aparam0,0)) means "objects that are in something and are aparam0"
                    # This concept represents objects that are both the action parameter AND related via the binary predicate
                    essential_concepts = [
                        f"c_and(c_primitive({aparam_pred},0),c_some(r_primitive({target_pred},0,1),c_primitive({aparam_pred},0)))",
                        f"c_and(c_primitive({aparam_pred},0),c_not(c_some(r_primitive({target_pred},0,1),c_primitive({aparam_pred},0))))"
                    ]
                
                for concept_str in essential_concepts:
                    try:
                        concept = factory.parse_concept(concept_str)
                        aparam_concepts[concept_str] = concept
                        log.debug(f"Created essential aparam concept: {concept_str}")
                    except Exception as e:
                        log.warning(f"Failed to create essential aparam concept {concept_str}: {e}")
            else:
                log.warning("No suitable predicate found for essential aparam features")
            
            log.info(f"Generated {len(aparam_concepts)} essential aparam0-based concepts")
            return aparam_concepts

        if targeted_config:
            # Generate only the specified targeted features
            log.info(f"Using targeted action-parameter features: {targeted_config}")
            predicates_to_use = targeted_config if isinstance(targeted_config, list) else []

            for pred_name in predicates_to_use:
                # Positive version: c_and(aparam0, predicate)
                try:
                    concept_str = f"c_and(c_primitive({aparam_pred},0),c_primitive({pred_name},0))"
                    concept = factory.parse_concept(concept_str)
                    aparam_concepts[concept_str] = concept
                    log.debug(f"Created targeted aparam concept: {concept_str}")
                except Exception as e:
                    log.warning(f"Failed to create targeted aparam concept for {pred_name}: {e}")

                # Negated version: c_and(aparam0, not(predicate))
                try:
                    concept_str = f"c_and(c_primitive({aparam_pred},0),c_not(c_primitive({pred_name},0)))"
                    concept = factory.parse_concept(concept_str)
                    aparam_concepts[concept_str] = concept
                    log.debug(f"Created targeted negated aparam concept: {concept_str}")
                except Exception as e:
                    log.debug(f"Failed to create targeted negated aparam concept for {pred_name}: {e}")

            log.info(f"Generated {len(aparam_concepts)} targeted aparam0-based concepts")
            return aparam_concepts

        # Fall back to generating all combinations (original behavior)
        log.info("No targeted_action_params config found, generating all aparam combinations")

        # Get all primitive predicates from the domain
        primitive_predicates = [p for p in domain.predicates if p.arity == 1]
        log.info(f"Found {len(primitive_predicates)} primitive unary predicates: {[p.name for p in primitive_predicates]}")

        # Also include NFA tracking predicates
        nfa_predicates = set()
        for state in self.states.keys():
            for pred in state:
                if isinstance(pred, Predicate) and str(pred.name).startswith('at_nfa_') and pred.arity == 1:
                    nfa_predicates.add(pred.name)
        log.info(f"Found {len(nfa_predicates)} NFA predicates: {sorted(nfa_predicates)}")

        all_unary_predicates = [p.name for p in primitive_predicates] + sorted(nfa_predicates)
        log.info(f"Total unary predicates for aparam concepts: {all_unary_predicates}")

        # Create concepts: c_and(c_primitive(aparam0,0), c_primitive(pred,0))
        # This represents "the action parameter has this property"
        for pred_name in all_unary_predicates:
            try:
                concept_str = f"c_and(c_primitive({aparam_pred},0),c_primitive({pred_name},0))"
                log.debug(f"Trying to parse concept: {concept_str}")
                concept = factory.parse_concept(concept_str)
                aparam_concepts[concept_str] = concept
                log.debug(f"Successfully created concept: {concept_str}")
            except Exception as e:
                log.warning(f"Failed to create aparam concept for {pred_name}: {e}")

        # Also add negated versions for important predicates
        important_preds = ['served', 'boarded'] + [p for p in all_unary_predicates if 'nfa' in p]
        for pred_name in important_preds:
            try:
                # Create concept: c_and(aparam0, not(predicate))
                concept_str = f"c_and(c_primitive({aparam_pred},0),c_not(c_primitive({pred_name},0)))"
                concept = factory.parse_concept(concept_str)
                aparam_concepts[concept_str] = concept
                log.debug(f"Successfully created negated concept: {concept_str}")
            except Exception as e:
                log.debug(f"Failed to create negated aparam concept for {pred_name}: {e}")

        log.info(f"Generated {len(aparam_concepts)} aparam0-based concepts")
        return aparam_concepts

    def save_feature_pool(self, path: str, selected_features: Collection[str] = None,
                          metadata: dict = None) -> None:
        """Save all generated features, concepts, and roles to a JSON file for reuse as seeds."""
        import json
        data = {
            "metadata": metadata or {},
            "selected_features": sorted(selected_features) if selected_features else [],
            "all_features": {
                "booleans": sorted(s for s in self.features if s.startswith("b_")),
                "numericals": sorted(s for s in self.features if s.startswith("n_")),
            },
            "concepts": sorted(self.concepts.keys()),
            "roles": sorted(self.roles.keys()),
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        log.info(f"Saved feature pool ({len(self.features)} features, "
                 f"{len(self.concepts)} concepts, {len(self.roles)} roles) to {path}")

    def inject_seed_features(self, seed_path: str) -> dict:
        """Load and inject seed features from a prior run's feature_pool.json.

        Parses seed features using the current vocabulary and merges them into the
        feature pool, deduplicating by string key. Features that reference predicates
        not in the current vocabulary (e.g., different NFA states) are skipped.

        Returns:
            Dict with counts of injected and skipped items.
        """
        import json
        factory = SyntacticElementFactory(self.vocabulary)

        with open(seed_path, 'r') as f:
            seed_data = json.load(f)

        counts = {"booleans": 0, "numericals": 0, "concepts": 0, "roles": 0, "skipped": 0}

        if self.config.get("include_boolean_features", True):
            for feat_str in seed_data.get("all_features", {}).get("booleans", []):
                if feat_str not in self.features:
                    try:
                        self.features[feat_str] = factory.parse_boolean(feat_str)
                        counts["booleans"] += 1
                    except Exception as e:
                        log.debug(f"Skipped seed boolean '{feat_str}': {e}")
                        counts["skipped"] += 1

        if self.config.get("include_numerical_features", True):
            for feat_str in seed_data.get("all_features", {}).get("numericals", []):
                if feat_str not in self.features:
                    try:
                        self.features[feat_str] = factory.parse_numerical(feat_str)
                        counts["numericals"] += 1
                    except Exception as e:
                        log.debug(f"Skipped seed numerical '{feat_str}': {e}")
                        counts["skipped"] += 1

        if self.config.get("include_concepts", False):
            for concept_str in seed_data.get("concepts", []):
                if concept_str not in self.concepts:
                    try:
                        self.concepts[concept_str] = factory.parse_concept(concept_str)
                        counts["concepts"] += 1
                    except Exception as e:
                        log.debug(f"Skipped seed concept '{concept_str}': {e}")
                        counts["skipped"] += 1

        if self.config.get("include_roles", False):
            for role_str in seed_data.get("roles", []):
                if role_str not in self.roles:
                    try:
                        self.roles[role_str] = factory.parse_role(role_str)
                        counts["roles"] += 1
                    except Exception as e:
                        log.debug(f"Skipped seed role '{role_str}': {e}")
                        counts["skipped"] += 1

        injected = counts["booleans"] + counts["numericals"] + counts["concepts"] + counts["roles"]
        log.info(f"Injected {injected} seed features ({counts['booleans']} bool, "
                 f"{counts['numericals']} num, {counts['skipped']} skipped)")
        return counts

    def node_to_action_augmented_state(self, problem: Problem, node: StateSpaceNode) -> None:
        self.node_id_to_action_aug_state_ids.setdefault((self.problem_name_to_id[problem.name], node.id), dict())
        for action in node.children.keys():
            fstate = get_action_augmented_state(problem, node.state, self.config, action)
            state_id = self.next_state_id
            self.next_state_id += 1
            self.states[fstate] = dlplan.core.State(
                state_id,
                self.instances[problem.name],
                [self.mappings[problem.name][fact] for fact in fstate],
            )
            self.node_id_to_action_aug_state_ids[(self.problem_name_to_id[problem.name], node.id)][action] = fstate
            self.state_id_to_node.setdefault(fstate, []).append(node)

    def node_to_param_augmented_state(self, problem: Problem, node: StateSpaceNode) -> None:
        # Build adjacency map for this problem (for goal-location predicates)
        adjacency = {}
        for pred in problem.init:
            if isinstance(pred, Predicate) and str(pred.name) == "adjacent":
                args = [str(t) for t in pred.terms]
                if len(args) == 2:
                    if args[0] not in adjacency:
                        adjacency[args[0]] = set()
                    adjacency[args[0]].add(args[1])

        self.node_id_to_param_aug_state_ids.setdefault((self.problem_name_to_id[problem.name], node.id), dict())
        for action in node.children.keys():
            self.node_id_to_param_aug_state_ids[(self.problem_name_to_id[problem.name], node.id)][action] = []
            for i, param in enumerate(action.parameters):
                fstate = get_param_augmented_state(
                    problem, node.state, i, param,
                    goal_constants=self.goal_constants, adjacency=adjacency
                )
                if fstate not in self.states:
                    state_id = self.next_state_id
                    self.next_state_id += 1
                    self.states[fstate] = dlplan.core.State(
                        state_id,
                        self.instances[problem.name],
                        [self.mappings[problem.name][fact] for fact in fstate],
                    )
                self.node_id_to_param_aug_state_ids[(self.problem_name_to_id[problem.name], node.id)][action].append(
                    fstate
                )
                self.state_id_to_node.setdefault(fstate, []).append(node)

    def node_to_state(self, problem: Problem, node: StateSpaceNode) -> None:
        state_id = self.next_state_id
        self.next_state_id += 1
        fstate = get_goal_augmented_state(problem, node.state)
        self.states[fstate] = dlplan.core.State(
            state_id,
            self.instances[problem.name],
            [self.mappings[problem.name][fact] for fact in fstate],
        )
        self.node_id_to_state_ids[(self.problem_name_to_id[problem.name], node.id)] = fstate
        self.state_id_to_node.setdefault(fstate, []).append(node)

    def generate_augmented_state_space(self, problem: Problem) -> StateSpaceGraph:
        return generate_state_space(self.domain, problem)

    def evaluate_concept(self, concept: str, problem: Problem, state: State) -> set[str]:
        return self.evaluate_concept_from_problem(concept, problem, state)

    def evaluate_role(self, role: str, problem: Problem, state: State) -> set[tuple[str, str]]:
        return self.evaluate_role_from_problem(role, problem, state)

    def evaluate_feature(self, feature: str, problem: Problem, state: State, action: Optional[Action] = None) -> bool:
        return self.evaluate_feature_from_problem(feature, problem, state, action)

    def get_augmented_dlplan_state(
        self, problem: Problem, state: State, action: Optional[Action] = None
    ) -> dlplan.core.State:
        return dlplan.core.State(
            -1,
            self.instances[problem.name],
            [
                self.mappings[problem.name][fact]
                for fact in get_action_augmented_state(problem, state, self.config, action)
            ],
        )

    def evaluate_feature_from_problem(
        self, feature: str, problem: Problem, state: State, action: Optional[Action] = None
    ) -> bool:
        feature = feature.strip('"')
        return self.features[feature].evaluate(self.get_augmented_dlplan_state(problem, state, action))

    def evaluate_role_from_problem(self, role: str, problem: Problem, state: State) -> set[tuple[str, str]]:
        role = role.strip('"')
        return set(
            [
                (self.obj_id_to_obj(problem, id1), self.obj_id_to_obj(problem, id2))
                for id1, id2 in self.roles[role]
                .evaluate(self.get_augmented_dlplan_state(problem, state))
                .to_sorted_vector()
            ]
        )

    def obj_id_to_obj(self, problem: Problem, obj_id: int) -> str:
        for obj in self.instances[problem.name].get_objects():
            if obj_id == obj.get_index():
                return obj.get_name()
        raise KeyError(f"Cannot find object with id {obj_id}")

    def evaluate_concept_from_problem(self, concept: str, problem: Problem, state: State) -> set[str]:
        concept = concept.strip('"')
        return set(
            [
                self.obj_id_to_obj(problem, id)
                for id in self.concepts[concept]
                .evaluate(self.get_augmented_dlplan_state(problem, state))
                .to_sorted_vector()
            ]
        )

    def is_concept_informative(self, concept_str: str) -> bool:
        for problem, state_graph in self.state_graphs.items():
            for node in state_graph.nodes.values():
                if node.goal and not self.config["include_goal_states"]:
                    continue
                if node.alive != Alive.ALIVE and not self.config["include_dead_states"]:
                    continue
                extension = self.evaluate_concept_from_problem(concept_str, self.problems[problem], node.state)
                if not extension:
                    return True
                for action in node.children.keys():
                    action_args = {str(p) for p in action.parameters}
                    if not action_args <= extension:
                        return True
        return False

    def compute_uninformative_concepts(self) -> set[str]:
        uninformative_concepts = set()
        for concept_str in self.concepts.keys():
            if not self.is_concept_informative(concept_str):
                uninformative_concepts.add(concept_str)
        log.info(f"Found {len(uninformative_concepts)} uninformative concept(s)")
        log.debug(", ".join(uninformative_concepts))
        return uninformative_concepts

    def is_role_informative(self, role_str: str) -> bool:
        for problem, state_graph in self.state_graphs.items():
            for node in state_graph.nodes.values():
                if node.goal and not self.config["include_goal_states"]:
                    continue
                if node.alive != Alive.ALIVE and not self.config["include_dead_states"]:
                    continue
                extension = self.evaluate_role_from_problem(role_str, self.problems[problem], node.state)
                if not extension:
                    return True
                log.debug(f"Role {role_str} extension: {extension}")
                for action in node.children.keys():
                    action_args = {str(p) for p in action.parameters}
                    for combination in itertools.permutations(action_args, 2):
                        log.debug(f"Checking action argument combination {combination}")
                        if combination not in extension:
                            log.debug(f"Action argument combination {combination} not in extension")
                            return True
        return False

    def compute_uninformative_roles(self) -> set[str]:
        uninformative_roles = set()
        for role_str in self.roles.keys():
            if not self.is_role_informative(role_str):
                uninformative_roles.add(role_str)
        log.info(f"Found {len(uninformative_roles)} uninformative role(s)")
        log.debug(", ".join(uninformative_roles))
        return uninformative_roles

    def is_feature_informative(self, feature: Feature) -> bool:
        has_false = False
        has_true = False
        for fstate, state in self.states.items():
            if all(
                [
                    node.goal
                    and not self.config["include_goal_states"]
                    or node.alive != Alive.ALIVE
                    and not self.config["include_dead_states"]
                    for node in self.state_id_to_node[fstate]
                ]
            ):
                continue
            eval = feature.evaluate(state)
            if eval:
                has_true = True
            else:
                has_false = True
            if has_true and has_false:
                return True
        return has_true and has_false

    def compute_uninformative_features(self) -> set[str]:
        uninformative_features = set()
        for feature_str, feature in self.features.items():
            if not self.is_feature_informative(feature):
                uninformative_features.add(feature_str)
        log.info(f"Found {len(uninformative_features)} uninformative feature(s)")
        log.debug(", ".join(uninformative_features))
        return uninformative_features

    def node_to_clingo(self, problem: Problem, node: StateSpaceNode, stats: dict) -> str:
        problem_id = self.problem_name_to_id[problem.name]
        clingo_program = ""
        clingo_program += (
            f"% " + ",".join([f'{p.name}({",".join([str(p) for p in p.terms])})' for p in node.state]) + "\n"
        )
        clingo_program += f"state({problem_id}, {node.id}).\n"
        if node.alive == Alive.PRUNED:
            clingo_program += f"pruned({problem_id}, {node.id}).\n"
            return clingo_program
        if node.alive == Alive.ALIVE:
            clingo_program += f"alive({problem_id}, {node.id}).\n"
        if node.alive != Alive.ALIVE and not self.config["include_dead_states"]:
            return clingo_program
        # Use node.goal if explicitly set (e.g., from augmented automaton)
        # Otherwise check PDDL goal
        if hasattr(node, 'goal') and isinstance(node.goal, bool):
            is_goal = node.goal
        else:
            is_goal = check_formula(node.state, problem.goal)
        if is_goal:
            clingo_program += f"goal({problem_id}, {node.id}).\n"
            if not self.config["include_goal_states"]:
                return clingo_program
        if self.config["include_actions"]:
            for action, aug_state in self.node_id_to_action_aug_state_ids[(problem_id, node.id)].items():
                aug_state_id = self.states[aug_state].get_index()
                action_str = f'"{action.name}({",".join([str(p) for p in action.parameters])})"'
                clingo_program += f"aug_state({problem_id}, {node.id}, {action_str}, {aug_state_id}).\n"
                for feature_str, feature in self.features.items():
                    if feature_str in stats["uninformative_features"]:
                        stats["num_skipped_feature_evals"] += 1
                        continue
                    feature_str = f'"{feature_str}"'
                    eval = feature.evaluate(self.states[aug_state])
                    if type(eval) is bool:
                        eval = 1 if eval else 0
                    clingo_program += f"eval({aug_state_id}, {feature_str}, {eval}).\n"
                    stats["num_feature_evals"] += 1
        if self.config["include_pristine_states"]:
            for feature_str, feature in self.features.items():
                if feature_str in stats["uninformative_features"]:
                    stats["num_skipped_feature_evals"] += 1
                    continue
                feature_str = f'"{feature_str}"'
                eval = feature.evaluate(self.states[self.node_id_to_state_ids[(problem_id, node.id)]])
                if type(eval) is bool:
                    eval = 1 if eval else 0
                clingo_program += f"eval({problem_id}, {node.id}, {feature_str}, {eval}).\n"
                stats["num_feature_evals"] += 1
        if self.config["include_action_params"]:
            for action, aug_states in self.node_id_to_param_aug_state_ids[(problem_id, node.id)].items():
                action_str = f'"{action.name}({",".join([str(p) for p in action.parameters])})"'
                for i, aug_state in enumerate(aug_states):
                    aug_state_id = self.states[aug_state].get_index()
                    clingo_program += f"aug_state({problem_id}, {node.id}, {action_str}, {i}, {aug_state_id}).\n"
                    for feature_str, feature in self.features.items():
                        if feature_str in stats["uninformative_features"]:
                            stats["num_skipped_feature_evals"] += 1
                            continue
                        feature_str = f'"{feature_str}"'
                        eval = feature.evaluate(self.states[aug_state])
                        if type(eval) is bool:
                            eval = 1 if eval else 0
                        clingo_program += f"aug_eval({aug_state_id}, {feature_str}, {eval}).\n"
                        stats["num_feature_evals"] += 1
        all_action_args = {str(p) for action in node.children.keys() for p in action.parameters}
        for concept_str, concept in self.concepts.items():
            if concept_str in stats["uninformative_concepts"]:
                # log.debug(f'Concept {concept_str} does not distinguish any action arguments, skipping')
                stats["num_skipped_concept_evals"] += len(
                    self.evaluate_concept_from_problem(f'"{concept_str}"', problem, node.state)
                )
                continue
            concept_str = f'"{concept_str}"'
            extension = self.evaluate_concept_from_problem(concept_str, problem, node.state)
            for obj in extension:
                if obj in all_action_args:
                    clingo_program += f'c_eval({problem_id}, {node.id}, {concept_str}, "{obj}").\n'
                    stats["num_concept_evals"] += 1
                else:
                    stats["num_skipped_concept_evals"] += 1
        for role_str, role in self.roles.items():
            if role_str in stats["uninformative_roles"]:
                # log.debug(f'Role {role_str} does not distinguish any action argument pairs, skipping')
                stats["num_skipped_role_evals"] += len(
                    self.evaluate_role_from_problem(f'"{role_str}"', problem, node.state)
                )
                continue
            role_str = f'"{role_str}"'
            for obj1, obj2 in self.evaluate_role_from_problem(role_str, problem, node.state):
                if obj1 in all_action_args and obj2 in all_action_args:
                    clingo_program += f'r_eval({problem_id}, {node.id}, {role_str}, "{obj1}", "{obj2}").\n'
                    stats["num_role_evals"] += 1
                else:
                    stats["num_skipped_role_evals"] += 1
        for action, children in node.children.items():
            action_str = f'"{action.name}({",".join([str(p) for p in action.parameters])})"'
            clingo_program += f'aname({action_str}, "{action.name}").\n'
            for child in children:
                clingo_program += f"trans({problem_id}, {node.id}, {action_str}, {child.id}).\n"
                if self.concepts or self.roles:
                    params = [f'"{p}"' for p in action.parameters]
                    for i, p in enumerate(params):
                        clingo_program += f"aparam({action_str}, {i}, {p}).\n"
        return clingo_program

    def to_clingo(self) -> str:
        stats = {
            "num_skipped_feature_evals": 0,
            "num_feature_evals": 0,
            "num_concept_evals": 0,
            "num_skipped_concept_evals": 0,
            "num_role_evals": 0,
            "num_skipped_role_evals": 0,
            "uninformative_features": (
                self.compute_uninformative_features() if self.config["prune_features"] else set()
            ),
            "uninformative_concepts": (
                self.compute_uninformative_concepts() if self.config["prune_concepts"] else set()
            ),
            "uninformative_roles": (self.compute_uninformative_roles() if self.config["prune_roles"] else set()),
        }
        clingo_program = ""
        for feature_str, feature in self.features.items():
            feature_str = f'"{feature_str}"'
            clingo_program += f"feature({feature_str}).\n"
            clingo_program += f"feature_complexity({feature_str}, {feature.compute_complexity()}).\n"
        for concept_str, concept in self.concepts.items():
            concept_str = f'"{concept_str}"'
            clingo_program += f"concept({concept_str}).\n"
            clingo_program += f"concept_complexity({concept_str}, {concept.compute_complexity()}).\n"
        for role_str, role in self.roles.items():
            role_str = f'"{role_str}"'
            clingo_program += f"role({role_str}).\n"
            clingo_program += f"role_complexity({role_str}, {role.compute_complexity()}).\n"

        # Add required features constraint if configured
        required_features = self.config.get("required_features", None)
        if required_features:
            log.info(f"Adding required features constraint: {required_features}")
            for feat in required_features:
                # Escape the feature string for Clingo
                feat_escaped = f'"{feat}"'
                clingo_program += f":- not selected({feat_escaped}).\n"
            log.info(f"Added {len(required_features)} required feature constraints")

        for state_graph in self.state_graphs.values():
            for node in state_graph.nodes.values():
                clingo_program += self.node_to_clingo(state_graph.problem, node, stats)
        log.info(
            f'Generated program with {stats["num_feature_evals"]} feature evaluations ({stats["num_skipped_feature_evals"]} skipped), '
            f'{stats["num_concept_evals"]} concept evaluations ({stats["num_skipped_concept_evals"]} skipped), '
            f'and {stats["num_role_evals"]} role evaluations ({stats["num_skipped_role_evals"]} skipped)'
        )
        return clingo_program
