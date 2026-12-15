"""
Monte Carlo Risk Analysis for Cut-and-Fill Mining
Cut & Fill Stope Geometry Optimizer
HYBRID: Single-Metal & Polymetallic | NSGA-II + TOPSIS + Monte Carlo

Author: Doğa Kasap
Institution: Hacettepe University Mining Engineering

"""

import numpy as np
from typing import Dict, Any, Optional
from dataclasses import dataclass
from scipy.stats import norm, lognorm, truncnorm, triang

from problem import CutAndFillProblem


@dataclass
class MonteCarloResult:
    """Container for Monte Carlo simulation results"""
    sim_npv: np.ndarray
    sim_sf: np.ndarray
    sim_unit_cost: np.ndarray
    sim_NSR: np.ndarray
    sim_ore_recovery: np.ndarray
    sim_Pb_grade: np.ndarray
    sim_Zn_grade: np.ndarray
    sim_Cu_grade: np.ndarray
    sim_Ag_grade: np.ndarray
    sim_Pb_price: np.ndarray
    sim_Zn_price: np.ndarray
    sim_Cu_price: np.ndarray
    sim_Ag_price: np.ndarray
    sim_Q: np.ndarray
    prob_failure: float
    prob_loss: float
    prob_subgrade: float
    expected_npv: float
    p10_npv: float
    p50_npv: float
    p90_npv: float
    n_simulations: int


class MonteCarloSimulator:
    """Monte Carlo uncertainty analysis for polymetallic mine optimization."""
    
    def __init__(self, baseline_design: Dict[str, float], baseline_params: Dict[str, Any]):
        self.baseline_design = baseline_design
        self.baseline_params = baseline_params
        self.problem_class = CutAndFillProblem
    
    # ── Distribution assignments ──────────────────────────────────────────────
    #
    # LOGNORMAL — Metal prices, ore grades, rock quality index Q.
    #   Rationale : These quantities are strictly positive and empirically
    #   right-skewed.  Ore grades follow lognormal distributions by geological
    #   convention (Journel & Huijbregts, 1978).  Commodity prices are modelled
    #   as lognormal in the resource economics literature (Dixit & Pindyck, 1994;
    #   Abdel Sabour & Poulin, 2006).  Rock mass Q is a product of six ratios and
    #   is well-described by a lognormal model (Barton, 2002).
    #   Parameterisation: σ_ln = sqrt(ln(1 + CV²)), μ_ln = ln(μ) − σ_ln²/2,
    #   so that E[X] = μ and Std[X]/E[X] = CV exactly.
    #   References:
    #     Journel, A. G., & Huijbregts, C. J. (1978). Mining Geostatistics.
    #       Academic Press, London.
    #     Dixit, A. K., & Pindyck, R. S. (1994). Investment Under Uncertainty.
    #       Princeton University Press.
    #     Abdel Sabour, S. A., & Poulin, R. (2006). Valuing real capital
    #       investments using the least-squares Monte Carlo method. The
    #       Engineering Economist, 51(2), 141–160.
    #     Barton, N. (2002). Some new Q-value correlations to assist in site
    #       characterisation and tunnel design. International Journal of Rock
    #       Mechanics and Mining Sciences, 39(2), 185–216.
    #
    # TRUNCATED NORMAL — Metallurgical recoveries.
    #   Rationale : Recoveries are physically bounded to [0, 100]%.  A standard
    #   normal would allow non-physical values above 100% or below 0%.
    #   Truncation at both bounds preserves the symmetric cost-estimation intent
    #   while enforcing physical validity (Vose, 2008).
    #   Reference:
    #     Vose, D. (2008). Risk Analysis: A Quantitative Guide (3rd ed.).
    #       John Wiley & Sons, Chichester.
    #
    # TRIANGULAR — Operating cost parameters (OPEX, processing cost).
    #   Rationale : Cost engineers naturally think in terms of three point
    #   estimates — minimum (best case), most likely (baseline), and maximum
    #   (worst case / overrun).  The triangular distribution directly encodes
    #   this expert knowledge without requiring distributional data (Vose, 2008;
    #   Hasan et al., 2023).  It is the standard distribution for OPEX
    #   uncertainty in mining project Monte Carlo evaluations (Topal, 2008;
    #   Cardozo et al., 2022).  Bounds are set symmetrically at ±2σ from the
    #   baseline (mode), with σ derived from the CV, covering ~95% of the
    #   equivalent normal range while capping unrealistic extremes.
    #   References:
    #     Vose, D. (2008). Risk Analysis: A Quantitative Guide (3rd ed.).
    #       John Wiley & Sons, Chichester.
    #     Topal, E. (2008). Evaluation of a mining project using DCF analysis,
    #       decision tree analysis, Monte Carlo simulation and real options.
    #       Resources Policy, 33(4), 185–196.
    #     Cardozo, F. A. L., et al. (2022). Monte Carlo simulation risk analysis
    #       for underground mining projects. REM – International Engineering
    #       Journal, 75(3).
    #     Hasan, I., et al. (2023). Using Monte Carlo simulation to support
    #       project investment decisions under uncertainty: Case of Jordan
    #       Phosphate Mines Company. International Review on Modelling and
    #       Simulations, 16(4).
    # ─────────────────────────────────────────────────────────────────────────

    LOGNORMAL_PARAMS = {
        # Metal prices
        'Pb_price_USD_t', 'Zn_price_USD_t', 'Cu_price_USD_t', 'Ag_price_USD_oz',
        # Ore grades
        'Pb_grade_pct', 'Zn_grade_pct', 'Cu_grade_pct', 'Ag_grade_gpt',
        # Rock mass quality
        'rock_Q_value', 'Q_prime_Mathews',
    }

    TRUNCATED_NORMAL_PARAMS = {
        # Metallurgical recoveries — bounded [0, 100]% or [0, 1]
        'Pb_recovery_pct', 'Zn_recovery_pct', 'Cu_recovery_pct', 'Ag_recovery_pct',
        'proc_recovery',
    }

    TRIANGULAR_PARAMS = {
        # Operating cost parameters — three-point expert estimate
        'mining_opex_cost', 'proc_cost', 'ga_cost',
        'backfill_cost_per_tonne', 'lift_setup_cost',
        'development_cost_per_level',
    }

    # All remaining parameters → normal with lower clip at 1% of baseline.

    def generate_lhs_samples(
        self,
        n_simulations: int,
        uncertainties: Dict[str, float],
        seed: Optional[int] = None
    ) -> Dict[str, np.ndarray]:
        """
        Generate Latin Hypercube Samples with per-parameter distributions.

        Distribution assignments
        ─────────────────────────
        Lognormal        : metal prices, ore grades, rock Q
                           (positive, right-skewed; Journel & Huijbregts 1978;
                            Dixit & Pindyck 1994; Barton 2002)
        Truncated Normal : metallurgical recoveries bounded to [0, 100]%
                           (Vose 2008)
        Triangular       : operating cost parameters — mode = baseline,
                           min = baseline − 2σ, max = baseline + 2σ
                           (Vose 2008; Topal 2008; Cardozo et al. 2022)
        Normal           : remaining parameters, clipped at 1% of baseline

        The LHS stratification is applied first on U(0,1), then each stratum
        sample is passed through the appropriate inverse CDF (ppf).  This
        preserves the space-filling property of LHS regardless of the
        marginal distribution chosen.
        """
        if seed is not None:
            np.random.seed(seed)

        n_params = len(uncertainties)
        lhs_uniform = np.zeros((n_simulations, n_params))

        for i in range(n_params):
            intervals = np.linspace(0, 1, n_simulations + 1)
            col = np.random.uniform(intervals[:-1], intervals[1:])
            lhs_uniform[:, i] = np.random.permutation(col)

        samples = {}

        for i, (param_name, uncertainty_pct) in enumerate(uncertainties.items()):
            mu  = self.baseline_params[param_name]
            cv  = uncertainty_pct / 100.0
            std = mu * cv
            # Guard ppf(0) = -inf and ppf(1) = +inf
            u = np.clip(lhs_uniform[:, i], 1e-9, 1.0 - 1e-9)

            if param_name in self.LOGNORMAL_PARAMS:
                # Match E[X] = μ and CV exactly via lognormal parameterisation.
                # Guard: if CV=0 (std=0), sigma_ln=0 → lognorm.ppf returns NaN; return point mass.
                if std == 0.0:
                    samples[param_name] = np.full(len(u), mu)
                else:
                    sigma_ln = np.sqrt(np.log(1.0 + cv ** 2))
                    mu_ln    = np.log(mu) - 0.5 * sigma_ln ** 2
                    samples[param_name] = lognorm.ppf(u, s=sigma_ln, scale=np.exp(mu_ln))

            elif param_name in self.TRUNCATED_NORMAL_PARAMS:
                # Truncated normal: enforce physical bounds [0, 100] or [0, 1].
                # Guard: if CV=0 (std=0), return point mass at baseline.
                if std == 0.0:
                    samples[param_name] = np.full(len(u), mu)
                else:
                    if mu > 1.0:   # stored as percentage, e.g. 88.0
                        lo, hi = 0.0, 100.0
                    else:          # stored as fraction, e.g. 0.88
                        lo, hi = 0.0, 1.0
                    a_clip = (lo - mu) / std
                    b_clip = (hi - mu) / std
                    samples[param_name] = truncnorm.ppf(
                        u, a=a_clip, b=b_clip, loc=mu, scale=std
                    )

            elif param_name in self.TRIANGULAR_PARAMS:
                # Triangular: mode = baseline, bounds at ±2σ.
                # scipy triang parameterisation: triang(c, loc=a, scale=b-a)
                # where c = (mode - a) / (b - a).
                # Guard: if CV=0 (std=0), the triangle degenerates to a point mass.
                if std == 0.0:
                    samples[param_name] = np.full(len(u), mu)
                else:
                    a_tri = max(mu - 2.0 * std, mu * 0.01)  # floor at 1% baseline
                    b_tri = mu + 2.0 * std
                    c_tri = (mu - a_tri) / (b_tri - a_tri)   # always 0.5 for symmetric
                    samples[param_name] = triang.ppf(
                        u, c=c_tri, loc=a_tri, scale=b_tri - a_tri
                    )

            else:
                # Normal: symmetric operational parameters.
                vals = norm.ppf(u, loc=mu, scale=std)
                samples[param_name] = np.maximum(vals, mu * 0.01)

        return samples
    
    def run(
        self,
        n_simulations: int = 10000,
        uncertainties: Optional[Dict[str, float]] = None,
        seed: Optional[int] = 42,
        verbose: bool = True
    ) -> MonteCarloResult:
        """Run Monte Carlo simulation."""
        
        if uncertainties is None:
            uncertainties = {
                'Pb_grade_pct': 20.0,
                'Zn_grade_pct': 20.0,
                'Cu_grade_pct': 25.0,
                'Ag_grade_gpt': 25.0,
                'Pb_price_USD_t': 15.0,
                'Zn_price_USD_t': 15.0,
                'Cu_price_USD_t': 18.0,
                'Ag_price_USD_oz': 20.0,
                'mining_opex_cost': 10.0,
                'proc_cost': 12.0,
                'rock_Q_value': 25.0,
                'Pb_recovery_pct': 5.0,
                'Zn_recovery_pct': 5.0,
            }
        
        if verbose:
            print("="*70)
            print("MONTE CARLO RISK ANALYSIS - POLYMETALLIC NSR")
            print("="*70)
            print(f"Simulations: {n_simulations:,}")
            print(f"Random seed: {seed}")
            print()
        
        samples = self.generate_lhs_samples(n_simulations, uncertainties, seed)
        
        width = self.baseline_design['width']
        length = self.baseline_design['length']
        n_lifts = int(self.baseline_design['n_lifts'])
        height = self.baseline_design['height']
        
        sim_npv = np.zeros(n_simulations)
        sim_sf = np.zeros(n_simulations)
        sim_unit_cost = np.zeros(n_simulations)
        sim_NSR = np.zeros(n_simulations)
        sim_ore_recovery = np.zeros(n_simulations)
        
        if verbose:
            print(f"Running {n_simulations:,} simulations...")
            print_interval = max(1, n_simulations // 10)
        
        for i in range(n_simulations):
            if verbose and (i % print_interval == 0 or i == n_simulations - 1):
                progress = ((i + 1) / n_simulations) * 100
                print(f"  Progress: {progress:.0f}%", end='\r')
            
            scenario_params = self.baseline_params.copy()
            for param_name, sampled_values in samples.items():
                scenario_params[param_name] = sampled_values[i]
            
            problem = self.problem_class(scenario_params)
            stability = problem.calculate_surface_stability(width, length, height)
            sim_sf[i] = stability['sf_controlling']
            
            economics = problem.calculate_total_npv(width, length, n_lifts)
            
            min_sf = scenario_params['min_safety_factor']
            if sim_sf[i] < min_sf:
                sim_npv[i] = -economics['total_cost']
                sim_unit_cost[i] = float('inf')
                sim_NSR[i] = 0
                sim_ore_recovery[i] = 0
            else:
                sim_npv[i] = economics['npv']
                sim_unit_cost[i] = economics['unit_cost']
                sim_NSR[i] = economics['average_NSR_USD_t']
                if economics['total_rom_tonnage'] > 0:
                    sim_ore_recovery[i] = (economics['total_ore_tonnage'] / 
                                           economics['total_rom_tonnage'] * 100)
                else:
                    sim_ore_recovery[i] = 0
        
        if verbose:
            print("  Progress: 100%")
            print("✅ Simulation complete")
            print()
        
        min_sf_baseline = self.baseline_params['min_safety_factor']
        prob_failure = (np.sum(sim_sf < min_sf_baseline) / n_simulations) * 100
        prob_loss = (np.sum(sim_npv < 0) / n_simulations) * 100
        # Use .get() — key absent in Single Metal mode (no NSR cutoff concept)
        cutoff_NSR = self.baseline_params.get('cutoff_NSR_USD_t', 0.0)
        prob_subgrade = (np.sum(sim_NSR < cutoff_NSR) / n_simulations) * 100
        
        expected_npv = np.mean(sim_npv)
        p10 = np.percentile(sim_npv, 10)
        p50 = np.percentile(sim_npv, 50)
        p90 = np.percentile(sim_npv, 90)
        
        if verbose:
            print("="*70)
            print("RISK ASSESSMENT RESULTS")
            print("="*70)
            print(f"Probability of Geotechnical Failure: {prob_failure:.2f}%")
            print(f"Probability of Economic Loss (NPV<0): {prob_loss:.2f}%")
            print(f"Probability of Sub-Grade Material:   {prob_subgrade:.2f}%")
            print()
            print(f"Expected NPV (Mean): ${expected_npv:,.0f}")
            print(f"P10 Conservative:    ${p10:,.0f}")
            print(f"P50 Median:          ${p50:,.0f}")
            print(f"P90 Optimistic:      ${p90:,.0f}")
            print("="*70)
        
        # For polymetallic fields: fall back to zeros if running in Single Metal mode.
        # For Q: params stores 'rock_Q_value'; 'Q_value' is the legacy MC key.
        _zeros = np.zeros(n_simulations)
        return MonteCarloResult(
            sim_npv=sim_npv,
            sim_sf=sim_sf,
            sim_unit_cost=sim_unit_cost,
            sim_NSR=sim_NSR,
            sim_ore_recovery=sim_ore_recovery,
            sim_Pb_grade=samples.get('Pb_grade_pct',
                np.full(n_simulations, self.baseline_params.get('Pb_grade_pct', 0.0))),
            sim_Zn_grade=samples.get('Zn_grade_pct',
                np.full(n_simulations, self.baseline_params.get('Zn_grade_pct', 0.0))),
            sim_Cu_grade=samples.get('Cu_grade_pct',
                np.full(n_simulations, self.baseline_params.get('Cu_grade_pct', 0.0))),
            sim_Ag_grade=samples.get('Ag_grade_gpt',
                np.full(n_simulations, self.baseline_params.get('Ag_grade_gpt', 0.0))),
            sim_Pb_price=samples.get('Pb_price_USD_t',
                np.full(n_simulations, self.baseline_params.get('Pb_price_USD_t', 0.0))),
            sim_Zn_price=samples.get('Zn_price_USD_t',
                np.full(n_simulations, self.baseline_params.get('Zn_price_USD_t', 0.0))),
            sim_Cu_price=samples.get('Cu_price_USD_t',
                np.full(n_simulations, self.baseline_params.get('Cu_price_USD_t', 0.0))),
            sim_Ag_price=samples.get('Ag_price_USD_oz',
                np.full(n_simulations, self.baseline_params.get('Ag_price_USD_oz', 0.0))),
            # Q_prime_Mathews drives SF (via Mathews N'); rock_Q_value drives Barton span.
            # Prefer the Mathews Q' sample for sim_Q since it's geotechnically relevant.
            # Fall back through all possible key names for backwards compatibility.
            sim_Q=samples.get('Q_prime_Mathews',
                samples.get('rock_Q_value',
                    samples.get('Q_value',
                        np.full(n_simulations, self.baseline_params.get(
                            'Q_prime_Mathews', self.baseline_params.get(
                                'rock_Q_value', self.baseline_params.get('Q_value', 10.0))))))),
            prob_failure=prob_failure,
            prob_loss=prob_loss,
            prob_subgrade=prob_subgrade,
            expected_npv=expected_npv,
            p10_npv=p10,
            p50_npv=p50,
            p90_npv=p90,
            n_simulations=n_simulations
        )


if __name__ == "__main__":
    from problem import create_default_inputs
    
    baseline_design = {'width': 6.5, 'length': 28.0, 'n_lifts': 13, 'height': 58.5}
    baseline_params = create_default_inputs()
    
    mc = MonteCarloSimulator(baseline_design, baseline_params)
    result = mc.run(n_simulations=1000, seed=42, verbose=True)
    
    print(f"\nExpected NPV: ${result.expected_npv:,.0f}")
    print(f"P10: ${result.p10_npv:,.0f}")