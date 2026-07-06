"""
Temporal Problem Loader: Combines PDDL problems with FOLTL temporal goals.

This module provides a unified interface for loading planning problems
with temporally extended goals specified in FOLTL.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pddl
import yaml
from pddl.core import Domain, Problem

from ..ltl.parser import Formula, parse_ltl

log = logging.getLogger('genteg.planning.problem')


@dataclass
class TemporalProblem:
    """
    A planning problem with a temporal goal.

    Attributes:
        domain: PDDL domain
        problem: PDDL problem (may have no goal or dummy goal)
        temporal_goal: FOLTL formula as parsed Formula object
        temporal_goal_str: Original FOLTL formula string
        name: Problem name
    """
    domain: Domain
    problem: Problem
    temporal_goal: Formula
    temporal_goal_str: str
    name: str

    def __str__(self):
        return f"TemporalProblem({self.name}, goal={self.temporal_goal_str})"


def load_temporal_problem(
    domain_file: str,
    problem_file: str,
    temporal_goal_file: Optional[str] = None,
    temporal_goal_str: Optional[str] = None
) -> TemporalProblem:
    """
    Load a planning problem with temporal goal.

    You can specify the temporal goal either:
    1. Via a separate file (YAML or .ltl format)
    2. Directly as a string

    Args:
        domain_file: Path to PDDL domain file
        problem_file: Path to PDDL problem file
        temporal_goal_file: Path to temporal goal specification file
        temporal_goal_str: Temporal goal as string (alternative to file)

    Returns:
        TemporalProblem instance

    Raises:
        ValueError: If neither temporal_goal_file nor temporal_goal_str is provided
        FileNotFoundError: If files don't exist
    """
    # Load PDDL domain and problem
    log.info(f"Loading domain from {domain_file}")
    domain = pddl.parse_domain(domain_file)

    log.info(f"Loading problem from {problem_file}")
    problem = pddl.parse_problem(problem_file)

    # Load temporal goal
    goal_str = None

    if temporal_goal_str:
        goal_str = temporal_goal_str
        log.info(f"Using provided temporal goal: {goal_str}")

    elif temporal_goal_file:
        log.info(f"Loading temporal goal from {temporal_goal_file}")
        goal_str = _load_temporal_goal_from_file(temporal_goal_file)

    else:
        raise ValueError("Must provide either temporal_goal_file or temporal_goal_str")

    # Parse the temporal goal
    log.debug(f"Parsing temporal goal: {goal_str}")
    temporal_goal = parse_ltl(goal_str)

    return TemporalProblem(
        domain=domain,
        problem=problem,
        temporal_goal=temporal_goal,
        temporal_goal_str=goal_str,
        name=problem.name
    )


def _load_temporal_goal_from_file(filepath: str) -> str:
    """
    Load temporal goal from a file.

    Supports:
    - .yaml/.yml files with 'temporal_goal' key
    - .ltl files with raw formula
    - .txt files with raw formula

    Args:
        filepath: Path to temporal goal file

    Returns:
        Temporal goal formula as string
    """
    path = Path(filepath)

    if not path.exists():
        raise FileNotFoundError(f"Temporal goal file not found: {filepath}")

    suffix = path.suffix.lower()

    if suffix in ['.yaml', '.yml']:
        with open(filepath, 'r') as f:
            data = yaml.safe_load(f)
            if 'temporal_goal' not in data:
                raise ValueError(f"YAML file must contain 'temporal_goal' key: {filepath}")
            return data['temporal_goal']

    elif suffix in ['.ltl', '.txt']:
        with open(filepath, 'r') as f:
            # Read first non-empty, non-comment line
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    return line
            raise ValueError(f"No temporal goal found in file: {filepath}")

    else:
        raise ValueError(f"Unsupported temporal goal file format: {suffix}")


def load_temporal_problems_from_directory(
    domain_file: str,
    problem_dir: str,
    temporal_goal_suffix: str = "_goal"
) -> list[TemporalProblem]:
    """
    Load multiple temporal problems from a directory.

    Expects files named like:
    - problem1.pddl + problem1_goal.yaml (or .ltl)
    - problem2.pddl + problem2_goal.yaml (or .ltl)

    Args:
        domain_file: Path to domain file
        problem_dir: Directory containing problem files
        temporal_goal_suffix: Suffix for temporal goal files (default: "_goal")

    Returns:
        List of TemporalProblem instances
    """
    problems = []
    problem_path = Path(problem_dir)

    # Find all .pddl files in directory
    for problem_file in sorted(problem_path.glob("*.pddl")):
        # Look for corresponding temporal goal file
        base_name = problem_file.stem

        # Try different extensions
        goal_file = None
        for ext in ['.yaml', '.yml', '.ltl', '.txt']:
            candidate = problem_path / f"{base_name}{temporal_goal_suffix}{ext}"
            if candidate.exists():
                goal_file = candidate
                break

        if goal_file:
            log.info(f"Loading problem {problem_file} with goal {goal_file}")
            problems.append(load_temporal_problem(
                domain_file=domain_file,
                problem_file=str(problem_file),
                temporal_goal_file=str(goal_file)
            ))
        else:
            log.warning(f"No temporal goal file found for {problem_file}, skipping")

    return problems


# Convenience function for loading with auto-detection
def load_problem(
    domain_file: str,
    problem_file: str,
    **kwargs
) -> TemporalProblem:
    """
    Auto-detect and load temporal problem.

    Will look for temporal goal file with same base name:
    - problem.pddl -> problem_goal.yaml / problem_goal.ltl / problem.ltl

    Args:
        domain_file: Path to domain file
        problem_file: Path to problem file
        **kwargs: Additional arguments passed to load_temporal_problem

    Returns:
        TemporalProblem instance
    """
    problem_path = Path(problem_file)
    base_name = problem_path.stem
    parent_dir = problem_path.parent

    # Auto-detect temporal goal file
    for suffix in ['_goal', '']:
        for ext in ['.yaml', '.yml', '.ltl', '.txt']:
            candidate = parent_dir / f"{base_name}{suffix}{ext}"
            if candidate.exists():
                log.info(f"Auto-detected temporal goal file: {candidate}")
                return load_temporal_problem(
                    domain_file=domain_file,
                    problem_file=problem_file,
                    temporal_goal_file=str(candidate),
                    **kwargs
                )

    # If no temporal goal file found, raise error
    raise FileNotFoundError(
        f"No temporal goal file found for {problem_file}. "
        f"Looked for: {base_name}_goal.[yaml|ltl|txt] or {base_name}.[ltl|txt]"
    )