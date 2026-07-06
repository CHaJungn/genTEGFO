import clingo
import os.path
import os
import logging
import time
from ..utils.iterator import MAX_COST

log = logging.getLogger(__name__)


def convert_arg(symbol):
    if symbol.type == clingo.SymbolType.Number:
        return symbol.number
    elif symbol.type == clingo.SymbolType.String:
        return symbol.string
    elif symbol.type == clingo.SymbolType.Function:
        return str(symbol)
    else:
        raise ValueError(f'Unknown symbol type: {symbol.type} for {symbol}')


class Solver:
    def __init__(self,
                 asp_code,
                 num_threads=None,
                 solve_prog='solve.lp',
                 max_cost=MAX_COST,
                 max_prune_cost=MAX_COST,
                 min_feature_complexity=None):
        self.asp_code = asp_code
        # Set parallel mode via command-line arguments for Clingo
        threads = num_threads or os.cpu_count()
        self.control = clingo.Control([f'-t{threads}'])
        # Load solve program from resources directory (sibling of learning/)
        resources_dir = os.path.join(os.path.dirname(__file__), '..', 'resources')
        self.control.load(os.path.join(resources_dir, solve_prog))
        self.control.add("instances", [], asp_code)
        parts = [("base", []), ("instances", [])]
        if max_cost < MAX_COST:
            parts.append(("limit_feature_cost", [clingo.Number(max_cost)]))
        if max_prune_cost < MAX_COST:
            parts.append(("limit_prune_cost", [clingo.Number(max_prune_cost)]))
        if min_feature_complexity:
            parts.append(("min_feature_complexity", [clingo.Number(min_feature_complexity)]))
        self.control.ground(parts)
        self.solution = None
        self.cost = None
        self.statistics = None
        self.start_time = None
        self.last_update = 0

    def on_model(self, model):
        if not self.solution:
            log.info('Found first solution')
        self.solution = dict()
        for symbol in model.symbols(shown=True):
            args = [convert_arg(arg) for arg in symbol.arguments]
            if len(args) == 0:
                self.solution.setdefault(symbol.name, set()).add(True)
            elif len(args) == 1:
                self.solution.setdefault(symbol.name, set()).add(args[0])
            else:
                self.solution.setdefault(symbol.name, set()).add(tuple([convert_arg(arg) for arg in symbol.arguments]))
        self.solution['cost'] = model.cost
        self.cost = model.cost

    def on_statistics(self, step, accumulated):
        """Progress callback - called periodically during solving."""
        current_time = time.time()
        if current_time - self.last_update >= 5:  # Update every 5 seconds
            elapsed = current_time - self.start_time
            try:
                stats = accumulated['solving']['solvers']
                if stats:
                    conflicts = stats.get('conflicts', 0)
                    choices = stats.get('choices', 0)
                    log.info(f'   Solving... {elapsed:.0f}s elapsed | Conflicts: {conflicts:,} | Choices: {choices:,}')
                else:
                    log.info(f'   Solving... {elapsed:.0f}s elapsed')
            except (KeyError, TypeError):
                # Statistics structure might vary, just show elapsed time
                log.info(f'   Solving... {elapsed:.0f}s elapsed')
            self.last_update = current_time

    def solve(self, show_progress=True):
        """Solve the ASP problem with optional progress tracking."""
        self.start_time = time.time()
        self.last_update = time.time()

        if show_progress:
            res = self.control.solve(on_model=self.on_model, on_statistics=self.on_statistics, async_=False)
        else:
            res = self.control.solve(on_model=self.on_model)

        self.statistics = self.control.statistics
        elapsed = time.time() - self.start_time
        log.info(f'   Solving completed in {elapsed:.1f}s')

        return res.satisfiable
