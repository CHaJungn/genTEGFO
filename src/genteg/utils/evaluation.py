"""
Evaluation utilities for policy assessment.
"""

import json
import csv
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
import pickle

log = logging.getLogger(__name__)


class EvaluationResult:
    """Container for single problem evaluation results."""

    def __init__(
        self,
        problem_name: str,
        num_blocks: int,
        initial_stacked: int,
        automaton_states: int,
        success: bool,
        actions_taken: Optional[List[str]] = None,
        error_message: Optional[str] = None,
        execution_time: Optional[float] = None,
        learned_steps: Optional[int] = None,
        fallback_steps: Optional[int] = None,
        revisit_steps: Optional[int] = None,
        fallback_ratio: Optional[float] = None,
        optimal_length: Optional[int] = None,
        length_ratio: Optional[float] = None,
        ablation_mode: Optional[str] = None,
    ):
        self.problem_name = problem_name
        self.num_blocks = num_blocks
        self.initial_stacked = initial_stacked
        self.automaton_states = automaton_states
        self.success = success
        self.actions_taken = actions_taken or []
        self.error_message = error_message
        self.execution_time = execution_time
        # Trust metrics — None when not applicable (e.g. feature-based path,
        # or BFS state cap exceeded for optimal_length).
        self.learned_steps = learned_steps
        self.fallback_steps = fallback_steps
        self.revisit_steps = revisit_steps
        self.fallback_ratio = fallback_ratio
        self.optimal_length = optimal_length
        self.length_ratio = length_ratio
        self.ablation_mode = ablation_mode

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'problem': self.problem_name,
            'blocks': self.num_blocks,
            'initial_stacked': self.initial_stacked,
            'automaton_states': self.automaton_states,
            'success': self.success,
            'num_actions': len(self.actions_taken),
            'actions': self.actions_taken,
            'error': self.error_message,
            'execution_time': self.execution_time,
            'learned_steps': self.learned_steps,
            'fallback_steps': self.fallback_steps,
            'revisit_steps': self.revisit_steps,
            'fallback_ratio': self.fallback_ratio,
            'optimal_length': self.optimal_length,
            'length_ratio': self.length_ratio,
            'ablation_mode': self.ablation_mode,
        }


class EvaluationSummary:
    """Container for aggregated evaluation results."""

    def __init__(
        self,
        train_problems: List[str],
        test_problems: List[str],
        policy_info: Dict[str, Any],
        results: List[EvaluationResult]
    ):
        self.train_problems = train_problems
        self.test_problems = test_problems
        self.policy_info = policy_info
        self.results = results
        self.timestamp = datetime.now().isoformat()

    def success_rate(self) -> float:
        """Calculate success rate."""
        if not self.results:
            return 0.0
        successes = sum(1 for r in self.results if r.success)
        return successes / len(self.results)

    def avg_actions(self) -> float:
        """Calculate average number of actions for successful runs."""
        successful = [r for r in self.results if r.success]
        if not successful:
            return 0.0
        return sum(len(r.actions_taken) for r in successful) / len(successful)

    def generalization_ratio(self) -> float:
        """Calculate generalization ratio (max test size / max train size)."""
        if not self.results:
            return 0.0
        max_test_blocks = max(r.num_blocks for r in self.results)
        # Extract from policy_info if available
        max_train_blocks = self.policy_info.get('max_train_blocks', max_test_blocks)
        return max_test_blocks / max_train_blocks if max_train_blocks > 0 else 0.0

    def avg_fallback_ratio(self) -> Optional[float]:
        """Mean fallback_ratio across successful runs that reported attribution."""
        vals = [r.fallback_ratio for r in self.results
                if r.success and r.fallback_ratio is not None]
        return sum(vals) / len(vals) if vals else None

    def avg_length_ratio(self) -> Optional[float]:
        """Mean length_ratio across successful runs where optimal length was computed."""
        vals = [r.length_ratio for r in self.results
                if r.success and r.length_ratio is not None]
        return sum(vals) / len(vals) if vals else None

    def trustworthy_success_count(self, max_fallback_ratio: float = 0.5) -> int:
        """Count of solved instances where fallback usage is below threshold.

        A success with high fallback_ratio is suspect — it may be the random-walk
        fallback rules stumbling onto the goal rather than the learned policy
        generalizing. Successes with no attribution data (fallback_ratio is None)
        are not counted as trustworthy.
        """
        return sum(1 for r in self.results
                   if r.success and r.fallback_ratio is not None
                   and r.fallback_ratio <= max_fallback_ratio)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'timestamp': self.timestamp,
            'train_problems': self.train_problems,
            'test_problems': self.test_problems,
            'policy_info': self.policy_info,
            'results': [r.to_dict() for r in self.results],
            'summary_stats': {
                'total_tests': len(self.results),
                'successes': sum(1 for r in self.results if r.success),
                'failures': sum(1 for r in self.results if not r.success),
                'success_rate': self.success_rate(),
                'avg_actions': self.avg_actions(),
                'generalization_ratio': self.generalization_ratio(),
                'avg_fallback_ratio': self.avg_fallback_ratio(),
                'avg_length_ratio': self.avg_length_ratio(),
                'trustworthy_successes': self.trustworthy_success_count(),
            }
        }


def save_policy(policy: Any, filepath: str) -> None:
    """
    Save policy to pickle file (GenFond-style).

    Args:
        policy: Policy object to save
        filepath: Path to save file
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'wb') as f:
        pickle.dump(policy, f)
    log.info(f"Policy saved to: {filepath}")


def load_policy(filepath: str) -> Any:
    """
    Load policy from pickle file (GenFond-style).

    Args:
        filepath: Path to policy file

    Returns:
        Loaded policy object
    """
    with open(filepath, 'rb') as f:
        policy = pickle.load(f)
    log.info(f"Policy loaded from: {filepath}")
    return policy


def save_results_json(summary: EvaluationSummary, filepath: str) -> None:
    """
    Save evaluation results to JSON file.

    Args:
        summary: EvaluationSummary object
        filepath: Path to JSON file
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w') as f:
        json.dump(summary.to_dict(), f, indent=2)
    log.info(f"Results saved to JSON: {filepath}")


def save_results_csv(summary: EvaluationSummary, filepath: str) -> None:
    """
    Save evaluation results to CSV file.

    Args:
        summary: EvaluationSummary object
        filepath: Path to CSV file
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'problem', 'blocks', 'initial_stacked', 'automaton_states',
            'success', 'num_actions', 'execution_time',
            'learned_steps', 'fallback_steps', 'revisit_steps',
            'fallback_ratio', 'optimal_length', 'length_ratio',
            'ablation_mode', 'error',
        ])
        writer.writeheader()
        for result in summary.results:
            row = result.to_dict()
            # Remove actions list for CSV (too large)
            row.pop('actions', None)
            writer.writerow(row)
    log.info(f"Results saved to CSV: {filepath}")


def print_results_table(summary: EvaluationSummary) -> None:
    """
    Print results in a formatted table (GenFond-style).

    Args:
        summary: EvaluationSummary object
    """
    log.info("="*80)
    log.info("EVALUATION RESULTS")
    log.info("="*80)
    log.info(f"Training set: {summary.train_problems}")
    log.info(f"Test set: {len(summary.test_problems)} instances")
    log.info("")
    log.info(f"{'Problem':<12} {'Objs':<6} {'Actions':<8} {'fb%':<6} "
             f"{'opt':<6} {'len_r':<7} {'Result'}")
    log.info("-" * 80)

    for result in summary.results:
        status = "SUCCESS" if result.success else "FAILED"
        actions = len(result.actions_taken) if result.success else "-"
        fb_pct = (f"{result.fallback_ratio*100:.0f}"
                  if result.fallback_ratio is not None else "-")
        opt = str(result.optimal_length) if result.optimal_length is not None else "-"
        lr = (f"{result.length_ratio:.2f}"
              if result.length_ratio is not None else "-")
        log.info(
            f"{result.problem_name:<12} {result.num_blocks:<6} "
            f"{str(actions):<8} {fb_pct:<6} {opt:<6} {lr:<7} {status}"
        )

    log.info("-" * 80)
    stats = summary.to_dict()['summary_stats']
    log.info(f"Success rate: {stats['successes']}/{stats['total_tests']} "
             f"({stats['success_rate']*100:.1f}%)")
    log.info(f"Average actions (successful): {stats['avg_actions']:.1f}")
    log.info(f"Generalization ratio: {stats['generalization_ratio']:.2f}x")
    if stats.get('avg_fallback_ratio') is not None:
        log.info(f"Avg fallback ratio (successes): "
                 f"{stats['avg_fallback_ratio']*100:.1f}%")
        log.info(f"Trustworthy successes (fallback ≤ 50%): "
                 f"{stats['trustworthy_successes']}/{stats['successes']}")
    if stats.get('avg_length_ratio') is not None:
        log.info(f"Avg length ratio (successes): {stats['avg_length_ratio']:.2f}×")
    log.info("="*80)


class ExperimentMetrics:
    """Container for IJCAI-table experiment metrics."""

    def __init__(
        self,
        domain: str = "",
        goal: str = "",
        temporal_goal_str: str = "",
        quantifier_type: str = "",
        total_problems: int = 0,
        num_train: int = 0,
        num_test: int = 0,
        total_solved: int = 0,
        success_rate: float = 0.0,
        max_train_objects: int = 0,
        max_all_objects: int = 0,
        nfa_states: int = 0,
        feature_pool_size: int = 0,
        selected_features: int = 0,
        num_rules: int = 0,
        max_complexity: int = 0,
        feature_cost: str = "",
        solve_cpu_time: Optional[float] = None,
        wall_time: float = 0.0,
        peak_memory_mb: float = 0.0,
        failure_indicator: str = "",
        policy_type: str = "",
    ):
        self.domain = domain
        self.goal = goal
        self.temporal_goal_str = temporal_goal_str
        self.quantifier_type = quantifier_type
        self.total_problems = total_problems
        self.num_train = num_train
        self.num_test = num_test
        self.total_solved = total_solved
        self.success_rate = success_rate
        self.max_train_objects = max_train_objects
        self.max_all_objects = max_all_objects
        self.nfa_states = nfa_states
        self.feature_pool_size = feature_pool_size
        self.selected_features = selected_features
        self.num_rules = num_rules
        self.max_complexity = max_complexity
        self.feature_cost = feature_cost
        self.solve_cpu_time = solve_cpu_time
        self.wall_time = wall_time
        self.peak_memory_mb = peak_memory_mb
        self.failure_indicator = failure_indicator
        self.policy_type = policy_type

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'ExperimentMetrics':
        """Create from dictionary (e.g., loaded from JSON)."""
        return cls(**{k: v for k, v in d.items() if k in cls.__init__.__code__.co_varnames})

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return self.__dict__.copy()

    def to_latex_row(self) -> str:
        """Generate a LaTeX table row matching IJCAI format.

        Columns: Domain & Q & |P| & |S| & |T| & |O|_T & |O|_P & t_solve & t_wall & mem & |F| & |Phi| & |C| & k*
        """
        q = self.quantifier_type if self.quantifier_type else "--"
        solve_t = f"{self.solve_cpu_time:.1f}" if self.solve_cpu_time is not None else "--"
        wall_t = f"{self.wall_time:.1f}" if self.wall_time else "--"
        mem = f"{self.peak_memory_mb:.0f}" if self.peak_memory_mb else "--"

        # Failure superscript
        fi = ""
        if self.failure_indicator:
            fi = f"$^{{{self.failure_indicator}}}$"

        solved_str = f"{self.total_solved}/{self.total_problems}{fi}"

        cols = [
            f"{self.domain}/{self.goal}",
            q,
            str(self.total_problems),
            solved_str,
            str(self.num_train),
            str(self.max_train_objects),
            str(self.max_all_objects),
            solve_t,
            wall_t,
            mem,
            str(self.feature_pool_size),
            str(self.selected_features),
            str(self.num_rules),
            str(self.max_complexity),
        ]
        return " & ".join(cols) + r" \\"


def save_all_results(
    summary: EvaluationSummary,
    output_dir: str,
    prefix: str = "results"
) -> Dict[str, str]:
    """
    Save results in all formats (JSON and CSV).
    Each run is organized into its own timestamped subfolder.

    Args:
        summary: EvaluationSummary object
        output_dir: Directory to save results
        prefix: Prefix for output files and subfolder name

    Returns:
        Dictionary mapping format to filepath
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Create a subfolder for this run
    run_dir = output_dir / f"{prefix}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    filepaths = {}

    # Save JSON (without timestamp in filename since it's in the folder name)
    json_path = run_dir / "results.json"
    save_results_json(summary, str(json_path))
    filepaths['json'] = str(json_path)

    # Save CSV
    csv_path = run_dir / "results.csv"
    save_results_csv(summary, str(csv_path))
    filepaths['csv'] = str(csv_path)

    # Save run directory path
    filepaths['run_dir'] = str(run_dir)

    # Print summary
    print_results_table(summary)

    return filepaths
