import argparse
import logging
import os
import pddl
import time
import resource
import tqdm
import sys
import pickle
from .utils.config import ConfigHandler, DEFAULT_TYPE_CONFIGS
from .learning.iterative_solver import solve
from .utils.iterator import MAX_COST

log = logging.getLogger('genteg')


def main():
    pass 
    #Parse args and config
    parser = argparse.ArgumentParser()
    parser.add_argument('domain_file')
    parser.add_argument('problem_file', nargs='*')
    parser.add_argument('--one-shot', action='store_true', help='solve all problems at once')
    parser.add_argument('--name', help='Name of the problem set (default: domain name)')
    parser.add_argument('--output', '-o', help='Output file for the resulting policy (as pickle dump)')
    parser.add_argument('-v', '--verbose', action='store_true')
    parser.add_argument('--config', type=argparse.FileType('r'), help='config file for parameters')
    parser.add_argument('--type', choices=DEFAULT_TYPE_CONFIGS.keys(), help='generate policies of the given type')
    config_args = parser.add_argument_group('config', 'Overwrite config parameters')
    config_args.add_argument('--min-complexity', type=int, help='start policy search with this max complexity')
    config_args.add_argument('--max-complexity', type=int, help='stop policy search with this max complexity')
    config_args.add_argument('-i', '--policy-iterations', type=int, help='number of policy iterations for testing')
    config_args.add_argument('--policy-steps',
                             type=int,
                             help='number of steps to execute policy for testing (0 for no limit)')
    config_args.add_argument('--max-memory', type=int, help='maximum memory to use in MB')
    config_args.add_argument('--dump-failed-policies', action='store_true', help='dump failed policies to file')
    config_args.add_argument('--keep-going', action='store_true', help='keep going after one training problem failed')
    config_args.add_argument('--continue-after-error',
                             action='store_true',
                             help='continue after error in policy execution')
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format='%(asctime)s %(levelname)-8s %(message)s')
    config = ConfigHandler(args.config, args.type, vars(args))
    for component, loglevel in config['log'].items():
        component = f'genteg.{component}'
        log.info(f'Setting log level for {component} to {loglevel}')
        logging.getLogger(component).setLevel(loglevel)
    if config['max_memory']:
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        resource.setrlimit(resource.RLIMIT_AS, (config['max_memory'] * 1024 * 1024, hard))
    total_wall_time_start = time.perf_counter()
    total_cpu_time_start = time.process_time()
    log.info('Parsing domain ...')
    domain = pddl.parse_domain(args.domain_file)
    log.info('Parsing problems ...')
    problems = []
    for f in tqdm.tqdm(args.problem_file, disable=None):
        problems.append(pddl.parse_problem(f))
    name = args.name if args.name else domain.name
    log.info('Starting policy generation for domain {}'.format(name))
    log.info(f'Generating policies of type {args.type}')
    #Get feature pool with domain, problem(generate compoound state space for each problem), config
    #Test one solver run with all problems first
    '''if args.one_shot:
        solve_cpu_time_start = time.process_time()
        solution = solve(domain,
                         problems,
                         config=config,
                         complexity=config['max_complexity'],
                         all_generators=False,
                         max_cost=MAX_COST,
                         max_prune_cost=MAX_COST)
        solve_cpu_time = time.process_time() - solve_cpu_time_start
        log.info(f'CPU time: {solve_cpu_time:.2f}s')
        mem_usage = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024
        log.info('Memory usage: {:.2f}MB'.format(mem_usage))
        if solution:
            policy, solve_stats = solution
            # stats.update(solve_stats)
        else:
            log.error('No policy found')
            sys.exit(1)
        log.info(f'Policy:\n{policy}')
        if args.output:
            with open(args.output, 'wb') as f:
                pickle.dump(policy, f)
        sys.exit(0)
    '''
    #Solve with solver
    #Get policy from solution


if __name__ == '__main__':
    main()