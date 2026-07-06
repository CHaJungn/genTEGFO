import logging
from typing import Mapping, Optional

import dlplan.core
import dlplan.generator as dlplan_gen
from dlplan.core import InstanceInfo, SyntacticElementFactory
from pddl.core import Domain
from pddl.logic import Predicate

from ..learning.features import (
    FeaturePool,
    construct_vocabulary_info,
    get_aparam_predicate,
)
from ..planning.grounding import ground, ground_domain_predicates

log = logging.getLogger("genteg.learning.feature_pool")


def create_feature_pool_from_product_automata(
    domain: Domain,
    product_automata: dict[str, 'ProductAutomaton'],
    config: Mapping,
    max_complexity: Optional[int] = None,
    all_generators: bool = False
) -> FeaturePool:
    """
    Create a FeaturePool from product automata (planning states × NFA states).

    This function creates features that can reason about both planning predicates
    and temporal progress (NFA state predicates like at_nfa_n1, at_nfa_n2, etc.).

    Args:
        domain: PDDL domain
        product_automata: Dict mapping problem names to ProductAutomaton objects
        config: Configuration mapping
        max_complexity: Maximum feature complexity
        all_generators: Whether to use all feature generators

    Returns:
        FeaturePool with features generated over augmented states
    """

    # Collect all NFA state names from all product automata
    nfa_states = set()
    for product in product_automata.values():
        nfa_states.update(product.nfa.states.keys())

    log.info(f"Creating feature pool with {len(nfa_states)} NFA state predicates")

    # Create vocabulary with NFA state predicates
    vocabulary = construct_vocabulary_info(domain, config, nfa_states=nfa_states)
    log.debug(f"Constructed vocabulary with NFA predicates")

    # Create a custom FeaturePool
    # We manually construct it since we have product automata instead of regular problems
    feature_pool = object.__new__(FeaturePool)
    feature_pool.domain = domain
    feature_pool.config = config

    # Extract problems from product automata
    problems = {name: pa.problem for name, pa in product_automata.items()}
    feature_pool.problems = problems
    feature_pool.problem_name_to_id = {name: i for i, name in enumerate(problems.keys())}

    # Initialize state tracking structures
    feature_pool.states = {}
    feature_pool.node_id_to_state_ids = {}
    feature_pool.node_id_to_action_aug_state_ids = {}
    feature_pool.node_id_to_param_aug_state_ids = {}
    feature_pool.state_id_to_node = {}
    feature_pool.state_graphs = {}
    feature_pool.instances = {}
    feature_pool.mappings = {}
    feature_pool.next_state_id = 0

    if not max_complexity:
        max_complexity = config["max_complexity"]

    # For each product automaton, create instances and add augmented states
    for problem_name, product in product_automata.items():
        problem = product.problem
        problem_id = feature_pool.problem_name_to_id[problem_name]

        # Create instance info with NFA predicates in vocabulary
        instance = InstanceInfo(problem_id, vocabulary)
        mapping = {}

        # Add objects
        for obj in problem.objects:
            instance.add_object(obj.name)

        # Add all ground predicates (planning + goal)
        for predicate in ground_domain_predicates(domain, problem):
            mapping[predicate] = instance.add_atom(predicate.name, [str(t) for t in predicate.terms])
            goal_predicate = Predicate(f"{predicate.name}_G", *predicate.terms)
            mapping[goal_predicate] = instance.add_atom(goal_predicate.name, [str(t) for t in predicate.terms])

        # Add NFA state predicates (0-arity)
        for nfa_state_name in nfa_states:
            nfa_predicate = product.nfa.create_state_predicate(nfa_state_name)
            mapping[nfa_predicate] = instance.add_atom(nfa_predicate.name, [])  # No terms for 0-arity

        # Handle action parameters if needed
        if config.get("include_actions") or config.get("include_action_params"):
            for action in ground(domain, problem):
                for i, param in enumerate(action.parameters):
                    idx = i if config.get("include_actions") else 0
                    aparam_pred = get_aparam_predicate(idx, param)
                    mapping[aparam_pred] = instance.add_atom(aparam_pred.name, [str(param)])

        feature_pool.instances[problem_name] = instance
        feature_pool.mappings[problem_name] = mapping

        # Convert product automaton to state space graph
        state_graph = product.to_state_space_graph(problem_name)
        feature_pool.state_graphs[problem_name] = state_graph

        # Add augmented states (already include NFA predicates)
        for augmented_state in product.get_augmented_states():
            state_id = feature_pool.next_state_id
            feature_pool.next_state_id += 1

            # Create DLPlan state
            try:
                atoms = [mapping[pred] for pred in augmented_state if pred in mapping]
                dlplan_state = dlplan.core.State(state_id, instance, atoms)
                feature_pool.states[augmented_state] = dlplan_state
            except KeyError as e:
                log.warning(f"Skipping state with unmapped predicate: {e}")
                continue

    # Generate features using DLPlan
    factory = SyntacticElementFactory(vocabulary)

    if config.get("preset_features", None):
        booleans = [factory.parse_boolean(f) for f in config["preset_features"].get("booleans", [])]
        numericals = [factory.parse_numerical(f) for f in config["preset_features"].get("numericals", [])]
        concepts = [factory.parse_concept(c) for c in config["preset_features"].get("concepts", [])]
        roles = [factory.parse_role(r) for r in config["preset_features"].get("roles", [])]
    else:
        if all_generators:
            feature_generator_kwargs = config.get("unrestricted_feature_generator", {})
        else:
            feature_generator_kwargs = config.get("feature_generator", {})

        booleans, numericals, concepts, roles = dlplan_gen.generate_features(
            factory,
            list(feature_pool.states.values()),
            max_complexity,
            max_complexity,
            max_complexity,
            max_complexity,
            max_complexity,
            3600,  # timeout
            10000,  # max feature count
            **feature_generator_kwargs,
        )

    # Store features
    feature_pool.features = {}
    feature_pool.concepts = {}
    feature_pool.roles = {}

    if config.get("include_boolean_features", True):
        for feature in booleans:
            feature_pool.features[str(feature)] = feature

    if config.get("include_numerical_features", True):
        for feature in numericals:
            feature_pool.features[str(feature)] = feature

    if config.get("include_concepts", False):
        feature_pool.concepts = {str(concept): concept for concept in concepts}

    if config.get("include_roles", False):
        feature_pool.roles = {str(role): role for role in roles}

    log.info(f"Generated {len(feature_pool.features)} features, {len(feature_pool.concepts)} concepts, "
             f"{len(feature_pool.roles)} roles over augmented states with NFA predicates")

    return feature_pool