"""
Cut & Fill Stope Geometry Optimizer
HYBRID: Single-Metal & Polymetallic | NSGA-II + TOPSIS + Monte Carlo

Author: Doğa Kasap
Institution: Hacettepe University Mining Engineering

"""

import numpy as np
from typing import Dict, Any, Optional
from dataclasses import dataclass

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.lhs import LHS
from pymoo.termination import get_termination
from pymoo.core.repair import Repair

from problem import CutAndFillProblem
from topsis import TOPSISSelector


class IntegerRepair(Repair):
    """Repair operator to ensure n_lifts is integer."""
    def _do(self, problem, X, **kwargs):
        X[:, 2] = np.round(X[:, 2])
        X[:, 2] = np.clip(X[:, 2], problem.xl[2], problem.xu[2])
        return X


@dataclass
class OptimizationResult:
    """Container for optimisation results."""
    X:                  np.ndarray
    F:                  np.ndarray
    best_idx:           int
    best_solution:      Dict[str, Any]
    algorithm_history:  Dict[str, Any]


class CutAndFillOptimizer:
    """
    High-level optimiser for cut-and-fill stope design.
    UPDATED for polymetallic NSR economics.

    Example
    -------
    >>> params = create_default_inputs('polymetallic')
    >>> optimizer = CutAndFillOptimizer(params)
    >>> result = optimizer.optimize(population_size=100, n_generations=200)
    >>> print(f"Best NPV: ${result.best_solution['npv']:,.0f}")
    >>> print(f"Avg NSR:  ${result.best_solution['average_NSR_USD_t']:.2f}/t")
    """

    def __init__(self, params: Dict[str, Any]):
        self.params  = params
        self.problem = CutAndFillProblem(params)
        self.result  = None

    def optimize(
        self,
        population_size: int = 500,
        n_generations: int = 300,
        topsis_weights: Optional[np.ndarray] = None,
        crossover_prob: float = 0.75,
        crossover_eta: float = 15,
        mutation_prob: float = 1/3,
        mutation_eta: float = 20,
        seed: Optional[int] = None,
        verbose: bool = True
    ) -> OptimizationResult:
        """
        Run complete NSGA-II + TOPSIS optimisation workflow.

        Parameters
        ----------
        population_size : int
        n_generations   : int
        topsis_weights  : np.ndarray [w_npv, w_cost], defaults to [0.5, 0.5]
        crossover_prob  : SBX crossover probability
        crossover_eta   : SBX distribution index
        mutation_prob   : PM mutation probability
        mutation_eta    : PM distribution index
        seed            : random seed
        verbose         : print progress and summary

        Returns
        -------
        OptimizationResult
        """

        if verbose:
            print("=" * 70)
            print("CUT-AND-FILL STOPE OPTIMISATION (POLYMETALLIC NSR)")
            print("=" * 70)
            print(f"Population size : {population_size}")
            print(f"Generations     : {n_generations}")
            print(f"Crossover prob  : {crossover_prob}")
            print(f"Mutation prob   : {mutation_prob}")
            print(f"Random seed     : {seed}")
            print()
            if self.problem.mode == 'polymetallic':
                print("Multi-Metal Grades (in-situ):")
                print(f"  Pb: {self.params['Pb_grade_pct']:.2f}%")
                print(f"  Zn: {self.params['Zn_grade_pct']:.2f}%")
                print(f"  Cu: {self.params['Cu_grade_pct']:.2f}%")
                print(f"  Ag: {self.params['Ag_grade_gpt']:.1f} g/t")
                print(f"Cut-off NSR: ${self.params.get('cutoff_NSR_USD_t', 0.0):.2f}/t")
            print()

        if seed is not None:
            np.random.seed(seed)

        algorithm = NSGA2(
            pop_size=population_size,
            sampling=LHS(),
            crossover=SBX(prob=crossover_prob, eta=crossover_eta),
            mutation=PM(eta=mutation_eta, prob=mutation_prob),
            repair=IntegerRepair(),
            eliminate_duplicates=True,
        )

        termination = get_termination("n_gen", n_generations)

        if verbose:
            print("Running NSGA-II optimisation...")

        res = minimize(
            self.problem, algorithm, termination,
            seed=seed, verbose=False, save_history=True
        )

        if verbose:
            print(f"✓ Optimisation complete")
            print(f"  Found {len(res.X)} Pareto-optimal solutions")
            print()

        X = res.X
        F = res.F

        # TOPSIS selection
        if verbose:
            print("Running TOPSIS multi-criteria decision making...")

        selector = TOPSISSelector(weights=topsis_weights)
        best_idx, closeness = selector.select(F)

        if verbose:
            print(f"✓ TOPSIS selection complete")
            print(f"  Best solution: #{best_idx + 1} "
                  f"(closeness = {closeness[best_idx]:.4f})")
            print()

        # Extract best solution details
        best_x   = X[best_idx]
        width    = best_x[0]
        length   = best_x[1]
        n_lifts  = int(np.round(best_x[2]))
        height   = n_lifts * self.params['lift_height']

        stability = self.problem.calculate_surface_stability(width, length, height)
        economics = self.problem.calculate_total_npv(width, length, n_lifts)

        # --- Unpack economics (all keys now exist in corrected problem.py) ---
        total_npv         = economics['npv']
        total_cost        = economics['total_cost']
        total_rom_tonnage = economics['total_rom_tonnage']   # FIX: was KeyError
        total_ore_tonnage = economics['total_ore_tonnage']   # FIX: was KeyError
        cumulative_time   = economics['cumulative_time']
        unit_cost         = economics['unit_cost']           # $/t ROM
        average_NSR       = economics['average_NSR_USD_t']   # FIX: was KeyError

        ore_recovery_pct = (
            total_ore_tonnage / total_rom_tonnage * 100.0
            if total_rom_tonnage > 0 else 0.0
        )

        best_solution = {
            'width':              width,
            'length':             length,
            'n_lifts':            n_lifts,
            'height':             height,
            'npv':                total_npv,
            'unit_cost':          unit_cost,            # $/t ROM
            'total_rom':          total_rom_tonnage,
            'total_ore':          total_ore_tonnage,
            'ore_recovery_pct':   ore_recovery_pct,
            'average_NSR_USD_t':  average_NSR,
            'total_time_days':    cumulative_time,
            'sf_back':            stability['sf_back'],
            'sf_hw':              stability['sf_hw'],
            'sf_fw':              stability['sf_fw'],
            'sf_controlling':     stability['sf_controlling'],
            'topsis_closeness':   closeness[best_idx],
            'topsis_rank':        1,
        }

        algorithm_history = {
            'n_generations':    n_generations,
            'population_size':  population_size,
            'n_function_evals': res.algorithm.evaluator.n_eval,
            'history':          res.history if hasattr(res, 'history') else None,
        }

        if verbose:
            print("=" * 70)
            print("OPTIMISATION SUMMARY")
            print("=" * 70)
            print(f"Optimal Dimensions:")
            print(f"  Width  : {width:.2f} m")
            print(f"  Length : {length:.2f} m")
            print(f"  Lifts  : {n_lifts}")
            print(f"  Height : {height:.2f} m")
            print()
            print(f"Economics:")
            print(f"  NPV                : ${total_npv:,.0f}")
            print(f"  Unit Cost ($/t ROM): ${unit_cost:.2f}")
            print(f"  Average NSR        : ${average_NSR:.2f}/t ROM")
            print(f"  ROM Tonnage        : {total_rom_tonnage:,.0f} t")
            print(f"  ORE Tonnage        : {total_ore_tonnage:,.0f} t")
            print(f"  Ore Recovery       : {ore_recovery_pct:.1f}%")
            print(f"  Total Time         : {cumulative_time:.0f} days "
                  f"({cumulative_time/365:.2f} years)")
            print()
            print(f"Stability (pseudo-SF = N'/N'_critical):")
            print(f"  SF Back        : {stability['sf_back']:.3f}")
            print(f"  SF Hangingwall : {stability['sf_hw']:.3f}")
            print(f"  SF Footwall    : {stability['sf_fw']:.3f}")
            print(f"  SF Controlling : {stability['sf_controlling']:.3f}")
            print("=" * 70)

        self.result = OptimizationResult(
            X=X, F=F, best_idx=best_idx,
            best_solution=best_solution,
            algorithm_history=algorithm_history,
        )
        return self.result


if __name__ == "__main__":
    from problem import create_default_inputs

    print("Testing CutAndFillOptimizer with NSR economics...\n")

    params = create_default_inputs('polymetallic')

    optimizer = CutAndFillOptimizer(params)
    result = optimizer.optimize(
        population_size=100, n_generations=100, seed=42
    )

    print(f"\n{'='*70}")
    print("FINAL BEST SOLUTION:")
    print(f"{'='*70}")
    sol = result.best_solution
    print(f"NPV          : ${sol['npv']:,.0f}")
    print(f"Unit Cost    : ${sol['unit_cost']:.2f}/t ROM")
    print(f"Avg NSR      : ${sol['average_NSR_USD_t']:.2f}/t")
    print(f"Dimensions   : {sol['width']:.1f} × {sol['length']:.1f} × {sol['height']:.1f} m")
    print(f"ROM Tonnage  : {sol['total_rom']:,.0f} t")
    print(f"ORE Tonnage  : {sol['total_ore']:,.0f} t")
    print(f"Recovery     : {sol['ore_recovery_pct']:.1f}%")