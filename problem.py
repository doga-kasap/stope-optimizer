"""
Cut & Fill Stope Geometry Optimizer
HYBRID: Single-Metal & Polymetallic | NSGA-II + TOPSIS + Monte Carlo

Author: Doğa Kasap
Institution: Hacettepe University Mining Engineering

Two-stage stability constraint system
--------------------------------------
Stage 1 — Barton Q Maximum Allowable Span (constraint g2)
  Span_max = 2 × ESR × Q^0.4   (Barton et al. 1974)
  Applied to stope WIDTH (the primary unsupported span of the gallery /
  production drive).  This is an initial geometric filter: the optimizer
  never considers a geometry whose span cannot physically be excavated.
  For Q = 10, ESR = 3 → Span_max = 15.1 m (exceeds our max_width bound).
  The constraint becomes binding for weaker rock (Q = 1 → 6 m; Q = 4 → 10 m).

Stage 2 — Mathews-Potvin Surface Stability (constraints g1, g3)
  N'_i      = Q' × A × B × C_i          (Mathews et al. 1981)
  HR_max_i  = 10^(0.573 + 0.338 log N') (Potvin 1988 stable-zone boundary)
  SF_i      = HR_max_i / HR_actual       (safety factor, dimensionless ratio)

  SF > 1 → inside Stable zone; SF < 1 → Potentially Unstable zone.

  The C factor is surface-dependent (gravity direction varies by surface):
    C_back = 8.0  — horizontal back (gravity perpendicular → max destabilisation)
    C_hw   = 2.0  — near-vertical hangingwall (gravity parallel → min effect)
  Both are within the valid chart range 2–8 (Mathews 1981).

  For a single stope, Q', A, and B are shared (rock mass properties);
  only C differs between surfaces.  This is the standard deterministic
  multi-surface extension of the Mathews method (see Brady & Brown 2004,
  Mawdesley et al. 2001).

References
----------
Barton, N., Lien, R., & Lunde, J. (1974). Engineering classification
  of rock masses for the design of tunnel support. Rock Mechanics, 6(4).
Mathews, K. E., Hoek, E., Wyllie, D. C., & Stewart, S. (1981).
  Prediction of stable excavation spans in mines.
Potvin, Y. (1988). Empirical open stope design in Canada.
  PhD thesis, University of British Columbia.
Brady, B. H. G., & Brown, E. T. (2004). Rock Mechanics for Underground
  Mining, 3rd ed. Springer.
Mawdesley, C., Trueman, R., & Whiten, W. (2001). Extending the
  Mathews stability graph for open-stope design. Mining Technology, 110(1).
"""

import numpy as np
from pymoo.core.problem import ElementwiseProblem
from typing import Dict, Any

_GRAMS_PER_TROY_OZ = 31.1035

class CutAndFillProblem(ElementwiseProblem):
    """HYBRID Problem - Auto-detects deposit type"""
    
    def __init__(self, params: Dict[str, Any]):
        self.params = params
        
        # Auto-detect mode
        if 'Pb_grade_pct' in params:
            self.mode = 'polymetallic'
        else:
            self.mode = 'single_metal'
        
        # Check cut-off
        if self.mode == 'single_metal':
            self.use_cutoff = params.get('cutoff_grade', 0.0) > 0
        else:
            self.use_cutoff = params.get('cutoff_NSR_USD_t', 0.0) > 0
        
        n_var = 3
        xl = np.array([params['min_width'], params['min_length'], params['min_num_lifts']])
        xu = np.array([params['max_width'], params['max_length'], params['max_num_lifts']])
        
        n_constr = 5 if self.use_cutoff else 4
        
        super().__init__(n_var=n_var, n_obj=2, n_ieq_constr=n_constr, xl=xl, xu=xu)
    
    def calculate_NSR_per_tonne(self, Pb_pct, Zn_pct, Cu_pct, Ag_gpt):
        """Calculate NSR for polymetallic ore"""
        if self.mode != 'polymetallic':
            raise ValueError("NSR only in polymetallic mode")
        
        # Lead
        Pb_rev = (Pb_pct/100) * (self.params['Pb_recovery_pct']/100) * \
                 (self.params['Pb_payable_pct']/100) * self.params['Pb_price_USD_t']
        # Zinc
        Zn_rev = (Zn_pct/100) * (self.params['Zn_recovery_pct']/100) * \
                 (self.params['Zn_payable_pct']/100) * self.params['Zn_price_USD_t']
        # Copper
        Cu_rev = (Cu_pct/100) * (self.params['Cu_recovery_pct']/100) * \
                 (self.params['Cu_payable_pct']/100) * self.params['Cu_price_USD_t']
        # Silver
        Ag_rev = (Ag_gpt/_GRAMS_PER_TROY_OZ) * (self.params['Ag_recovery_pct']/100) * \
                 (self.params['Ag_payable_pct']/100) * self.params['Ag_price_USD_oz']
        
        gross = Pb_rev + Zn_rev + Cu_rev + Ag_rev
        TC_RC = self.params.get('Pb_TC_RC_USD_t',0) + self.params.get('Zn_TC_RC_USD_t',0) + \
                self.params.get('Cu_TC_RC_USD_t',0)
        
        return gross - TC_RC
    
    @staticmethod
    def C_from_dip(dip_degrees: float) -> float:
        """
        Compute the Mathews (1981) gravity factor C from surface dip angle.

        Formula:  C(δ) = 2 + 6 · cos²(δ)

        This is the analytical expression that describes the C-factor curve
        in the original Mathews et al. (1981) stability chart.

        Parameters
        ----------
        dip_degrees : float
            Dip of the surface from horizontal, in degrees.
            0° = horizontal (stope back), 90° = vertical (wall).

        Returns
        -------
        float
            C factor in the range [2.0, 8.0].

        Reference points from Mathews (1981) / Potvin (1988):
            δ  =   0°  →  C = 8.00  (horizontal back)
            δ  =  30°  →  C = 6.50
            δ  =  45°  →  C = 5.00
            δ  =  60°  →  C = 3.50
            δ  =  75°  →  C = 2.40
            δ  =  90°  →  C = 2.00  (vertical wall)

        References
        ----------
        Mathews, K. E., Hoek, E., Wyllie, D. C., & Stewart, S. (1981).
        Potvin, Y. (1988). Empirical open stope design in Canada. UBC PhD thesis.
        Brady, B. H. G., & Brown, E. T. (2004). Rock Mechanics for Underground
          Mining, 3rd ed. Springer.
        """
        dip_rad = np.radians(float(dip_degrees))
        return 2.0 + 6.0 * np.cos(dip_rad) ** 2

    def calculate_surface_stability(self, width, length, height):
        """
        Two-surface Mathews-Potvin stability assessment.

        Evaluates back and hangingwall independently using surface-specific
        C factors, then reports the controlling (minimum) SF.

        Safety Factor:
            SF_i = HR_max_i / HR_actual_i
            HR_max_i = 10^(0.573 + 0.338 × log₁₀(N'_i))   [Potvin 1988]
            N'_i     = Q' × A × B × C_i                    [Mathews 1981]

        C factor defaults for cut-and-fill (horizontal cuts, steep-dip vein):
            C_back = 8.0  — flat horizontal back (gravity perpendicular to surface)
            C_hw   = 2.0  — near-vertical hangingwall (~75° dip, gravity parallel)

        Footwall is approximated as SF_fw = SF_hw × footwall_stability_factor.
        Footwall instability is uncommon in steep-dip C&F because gravity
        acts into (not away from) the footwall face.

        Returns all intermediate values for full traceability and debugging.
        """
        Q_prime   = self.params.get('Q_prime_Mathews', 8.0)
        A         = self.params.get('factor_A_Mathews', 0.8)
        B         = self.params.get('factor_B_Mathews', 0.9)
        fw_factor = self.params.get('footwall_stability_factor', 1.25)

        # ── C factor resolution ──────────────────────────────────────────
        # Primary path: derive from dip_angle via Mathews formula C = 2+6cos²(δ).
        # Override path: explicit factor_C_back / factor_C_hw in params.
        #
        # Back surface: always horizontal in cut-and-fill (each cut is a flat
        # ceiling), so δ_back = 0° → C_back = 8.0 regardless of orebody dip.
        #
        # Hangingwall: dips at the orebody dip angle.
        dip_angle = self.params.get('dip_angle', 75.0)
        C_back = self.params.get('factor_C_back', self.C_from_dip(0.0))        # = 8.0
        C_hw   = self.params.get('factor_C_hw',   self.C_from_dip(dip_angle))

        # ── Stability numbers ───────────────────────────────────────────
        N_prime_back = Q_prime * A * B * C_back
        N_prime_hw   = Q_prime * A * B * C_hw

        # ── Hydraulic radii ─────────────────────────────────────────────
        # Back surface:        W × L face (plan view)
        # Hangingwall surface: H × L face (elevation view)
        HR_back = (width  * length) / (2 * (width  + length))
        HR_hw   = (height * length) / (2 * (height + length))

        # ── Potvin stable-zone boundary ─────────────────────────────────
        # Guard against log(0) for degenerate inputs
        HR_max_back = 10 ** (0.573 + 0.338 * np.log10(max(N_prime_back, 1e-6)))
        HR_max_hw   = 10 ** (0.573 + 0.338 * np.log10(max(N_prime_hw,   1e-6)))

        # ── Safety factors ──────────────────────────────────────────────
        # Clipped at 0.1 to prevent numerical issues for degenerate geometries
        SF_back = max(HR_max_back / HR_back, 0.1) if HR_back > 0 else 99.0
        SF_hw   = max(HR_max_hw   / HR_hw,   0.1) if HR_hw   > 0 else 99.0
        SF_fw   = SF_hw * fw_factor

        return {
            'sf_back':      SF_back,
            'sf_hw':        SF_hw,
            'sf_fw':        SF_fw,
            'sf_controlling': min(SF_back, SF_hw, SF_fw),
            'HR_back':      HR_back,
            'HR_hw':        HR_hw,
            'HR_max_back':  HR_max_back,
            'HR_max_hw':    HR_max_hw,
            'N_prime_back': N_prime_back,
            'N_prime_hw':   N_prime_hw,
        }
    
    def calculate_lift_economics(self, width, length, lift_height, lift_number, cumulative_time):
        """Calculate lift economics - mode dependent"""
        
        # Tonnages
        total_vol = width * lift_height * length
        ore_thick = self.params.get('ore_thickness', 6.0)
        
        ore_vol = min(total_vol, ore_thick * lift_height * length)
        waste_vol = total_vol - ore_vol
        
        mining_rec = self.params.get('mining_recovery', 0.95)
        ore_vol_rec = ore_vol * mining_rec
        
        # Dilution
        base_dil = self.params.get('dilution_factor', 0.10)
        bf_red = self.params.get('backfill_dilution_reduction', 0.7)
        eff_dil = base_dil if lift_number == 0 else base_dil * (1 - bf_red)
        
        dil_vol = ore_vol_rec * (eff_dil / (1 - eff_dil))
        
        ore_dens = self.params.get('ore_density', 2.8)
        waste_dens = self.params.get('waste_density', 2.7)
        
        ton_ore = ore_vol_rec * ore_dens
        ton_waste = (waste_vol + dil_vol) * waste_dens
        rom_ton = ton_ore + ton_waste
        
        # Revenue (mode-dependent)
        if self.mode == 'single_metal':
            insitu_grade = self.params['stope_grade']
            dil_grade = (insitu_grade * ton_ore) / rom_ton if rom_ton > 0 else 0
            
            if self.params['grade_unit'] == 'percent':
                cont_metal = rom_ton * (dil_grade / 100)
            else:  # gpt
                cont_metal = (rom_ton * dil_grade) / _GRAMS_PER_TROY_OZ
            
            rec_metal = cont_metal * self.params['proc_recovery']
            pay_metal = rec_metal * self.params['payability']
            gross_rev = pay_metal * self.params['metal_price']
            
            grade_value = dil_grade
            
        else:  # polymetallic
            insitu_Pb = self.params['Pb_grade_pct']
            insitu_Zn = self.params['Zn_grade_pct']
            insitu_Cu = self.params['Cu_grade_pct']
            insitu_Ag = self.params['Ag_grade_gpt']
            
            if rom_ton > 0:
                dil_Pb = (insitu_Pb * ton_ore) / rom_ton
                dil_Zn = (insitu_Zn * ton_ore) / rom_ton
                dil_Cu = (insitu_Cu * ton_ore) / rom_ton
                dil_Ag = (insitu_Ag * ton_ore) / rom_ton
            else:
                dil_Pb = dil_Zn = dil_Cu = dil_Ag = 0
            
            NSR = self.calculate_NSR_per_tonne(dil_Pb, dil_Zn, dil_Cu, dil_Ag)
            gross_rev = NSR * rom_ton
            grade_value = NSR
        
        royalty = gross_rev * self.params.get('royalty_rate', 0.05)
        lift_rev = gross_rev - royalty
        
        # Costs
        mining_cost = rom_ton * self.params['mining_opex_cost']
        proc_cost = rom_ton * self.params['proc_cost']
        ga_cost = rom_ton * self.params['ga_cost']
        
        bf_ton = total_vol * self.params.get('backfill_density', 1.8)
        bf_cost = bf_ton * self.params['backfill_cost_per_tonne']
        
        # Time
        blast_t = self.params.get('blast_time_days', 1)
        muck_t = rom_ton / self.params.get('mucking_rate_tpd', 500)
        fill_t = bf_ton / self.params.get('backfill_rate_tpd', 300)
        cure_t = self.params.get('backfill_cure_days', 5)
        cycle_t = blast_t + muck_t + fill_t + cure_t
        
        daily_cost = (self.params.get('ventilation_cost_per_day', 500) +
                     self.params.get('equipment_standby_per_day', 1000) +
                     self.params.get('supervision_per_day', 800))
        time_cost = daily_cost * cycle_t
        
        setup_cost = self.params.get('lift_setup_cost', 5000)
        
        total_cost = mining_cost + proc_cost + ga_cost + bf_cost + time_cost + setup_cost
        
        return {
            'revenue':     lift_rev,
            'cost':        total_cost,
            'time':        cycle_t,
            'tonnage':     rom_ton,       # ROM (ore + waste + dilution)
            'ore_tonnage': ton_ore,       # pure ore tonnes (no waste, no dilution)
            'profit':      lift_rev - total_cost,
            'grade_value': grade_value    # diluted grade (single) or NSR $/t (poly)
        }
    
    def calculate_total_npv(self, width, length, n_lifts):
        """Calculate total NPV across all lifts with discounting."""
        lift_height = self.params['lift_height']
        total_height = n_lifts * lift_height

        total_npv          = 0.0
        total_cost         = 0.0
        total_rom_tonnage  = 0.0   # ROM = ore + waste + dilution
        total_ore_tonnage  = 0.0   # pure ore tonnes (used for recovery %)
        total_grade_value  = 0.0   # weighted sum: grade_value × rom_tonnage
        cumulative_time    = 0.0

        annual_disc = self.params.get('discount_rate', 0.12)
        daily_disc  = (1 + annual_disc) ** (1 / 365) - 1

        for lift_num in range(n_lifts):
            lift_res = self.calculate_lift_economics(
                width, length, lift_height, lift_num, cumulative_time
            )

            disc_factor     = 1 / ((1 + daily_disc) ** cumulative_time)
            total_npv      += lift_res['profit'] * disc_factor
            total_cost     += lift_res['cost']
            total_rom_tonnage += lift_res['tonnage']
            total_ore_tonnage += lift_res['ore_tonnage']
            total_grade_value += lift_res['grade_value'] * lift_res['tonnage']
            cumulative_time   += lift_res['time']

        # Development cost
        level_int  = self.params.get('level_interval', 20)
        num_levels = int(np.ceil(total_height / level_int))
        dev_cost   = num_levels * self.params.get('development_cost_per_level', 50000)
        total_npv  -= dev_cost
        total_cost += dev_cost

        # Per-tonne metrics (on ROM basis, consistent with cost structure)
        unit_cost       = total_cost / total_rom_tonnage if total_rom_tonnage > 0 else float('inf')
        avg_grade_value = total_grade_value / total_rom_tonnage if total_rom_tonnage > 0 else 0.0

        return {
            # ── primary keys (used by optimization.py and monte_carlo.py) ──
            'npv':               total_npv,
            'total_cost':        total_cost,
            'total_rom_tonnage': total_rom_tonnage,
            'total_ore_tonnage': total_ore_tonnage,
            'cumulative_time':   cumulative_time,
            'unit_cost':         unit_cost,
            'average_NSR_USD_t': avg_grade_value,   # NSR $/t in poly mode; grade in single mode
            # ── legacy aliases (keep _evaluate and any other callers working) ──
            'total_tonnage':     total_rom_tonnage,  # backwards compat
            'average_grade_value': avg_grade_value,  # backwards compat
        }
    
    def _evaluate(self, x, out, *args, **kwargs):
        """Evaluate problem"""
        width, length = x[0], x[1]
        n_lifts = int(np.round(x[2]))
        height = n_lifts * self.params['lift_height']
        
        stab = self.calculate_surface_stability(width, length, height)
        econ = self.calculate_total_npv(width, length, n_lifts)
        
        out["F"] = np.array([-econ['npv'], econ['unit_cost']])

        min_sf = self.params.get('min_safety_factor', 1.3)

        # ── g1: Mathews-Potvin back surface SF ──────────────────────────
        # SF_back = HR_max_back / HR_back  (Potvin 1988 stable-zone boundary)
        # Violated when back SF drops below minimum required SF.
        g1 = min_sf - stab['sf_back']

        # ── g2: Barton Q Maximum Allowable Span ─────────────────────────
        # Span_max = 2 × ESR × Q^0.4   (Barton et al. 1974)
        # Applied to stope WIDTH — the primary unsupported gallery span.
        # This is an independent initial filter: the optimizer never explores
        # geometries that cannot physically be excavated for this rock quality.
        # Note: for Q=10, ESR=3 → Span_max=15.1 m; constraint binds for Q<4.
        esr     = self.params.get('esr', 3.0)
        Q_rock  = self.params.get('rock_Q_value', 10.0)
        span_max = 2.0 * esr * (Q_rock ** 0.4)
        g2 = width - span_max

        # ── g3: Mathews-Potvin controlling surface SF ────────────────────
        # SF_controlling = min(SF_back, SF_hw, SF_fw)
        # In practice the hangingwall governs for C&F at 15–20 m height.
        g3 = min_sf - stab['sf_controlling']
        
        bf_need = width * length * height * self.params.get('backfill_density', 1.8)
        bf_max = self.params.get('total_backfill_capacity_tonnes', 1e9)
        g4 = bf_need - bf_max
        
        if self.use_cutoff:
            cutoff = self.params.get('cutoff_grade' if self.mode == 'single_metal' else 'cutoff_NSR_USD_t', 0.0)
            g5 = cutoff - econ['average_grade_value']
            out["G"] = np.array([g1, g2, g3, g4, g5])
        else:
            out["G"] = np.array([g1, g2, g3, g4])
        
        out["sf_back"] = stab['sf_back']
        out["sf_hw"] = stab['sf_hw']
        out["sf_controlling"] = stab['sf_controlling']
        out["total_tonnage"] = econ['total_tonnage']
        out["total_time_days"] = econ['cumulative_time']

def create_default_inputs(mode: str = 'single_metal') -> dict:
    """
    Return a complete parameter dictionary for the given deposit mode.

    Parameters
    ----------
    mode : str
        'single_metal'  — returns original single-metal defaults (backwards compatible).
        'polymetallic'  — returns base params with polymetallic keys merged in.
                          The single-metal keys (stope_grade, metal_price, etc.) are
                          still present so any shared code paths don't KeyError.
    """
    base = {
        # ── Search space bounds ──────────────────────────────────────────
        'min_width': 3.0, 'max_width': 8.0,
        'min_length': 10.0, 'max_length': 50.0,
        'min_num_lifts': 3, 'max_num_lifts': 5,   
        'lift_height': 5.0,
        # ── Orebody geometry ────────────────────────────────────────────
        'ore_thickness': 4.0, 'dip_angle': 70,
        'ore_density': 3.5, 'waste_density': 2.76,
        # ── Single-metal grade / economics (kept for backwards compat) ──
        'stope_grade': 2.5, 'grade_unit': 'percent',
        'proc_recovery': 0.88, 'payability': 0.95,
        'metal_price': 8500, 'cutoff_grade': 0.0,
        # ── Mining parameters ───────────────────────────────────────────
        'mining_recovery': 0.95,
        'dilution_factor': 0.10, 'backfill_dilution_reduction': 0.7,
        # ── Financial ───────────────────────────────────────────────────
        'royalty_rate': 0.05, 'discount_rate': 0.12,
        # ── Costs ($/t ROM) ─────────────────────────────────────────────
        'mining_opex_cost': 45.0, 'proc_cost': 39.6, 'ga_cost': 6.5,
        'backfill_cost_per_tonne': 4.0, 'backfill_density': 1.8,
        # ── Cycle time ──────────────────────────────────────────────────
        'ventilation_cost_per_day': 500, 'equipment_standby_per_day': 1000,
        'supervision_per_day': 800, 'blast_time_days': 1.0,
        'mucking_rate_tpd': 500, 'backfill_rate_tpd': 300, 'backfill_cure_days': 5,
        # ── Geotechnical ────────────────────────────────────────────────
        'rock_Q_value': 2.71, 'Q_prime_Mathews': 4.2, 'esr': 3.0,
        'factor_A_Mathews': 0.8, 'factor_B_Mathews': 0.9,
        # C factor is derived from dip_angle via C(δ) = 2 + 6·cos²(δ).
        # With dip_angle = 70°: C_back = 8.0, C_hw = computed from dip.
        # Manual overrides can be provided as 'factor_C_back' / 'factor_C_hw'.
        'footwall_stability_factor': 1.25, 'min_safety_factor': 1.3,
        # ── Development ─────────────────────────────────────────────────
        'level_interval': 20, 'development_cost_per_level': 150000,
        'lift_setup_cost': 5000, 'total_backfill_capacity_tonnes': 1e9,
    }

    if mode == 'polymetallic':
        polymetallic_keys = {
            # Grades (in-situ)
            'Pb_grade_pct': 4.2,
            'Zn_grade_pct': 8.7,
            'Cu_grade_pct': 0.6,
            'Ag_grade_gpt': 45.0,
            # Prices
            'Pb_price_USD_t': 2100.0,
            'Zn_price_USD_t': 2600.0,
            'Cu_price_USD_t': 8500.0,
            'Ag_price_USD_oz': 22.0,
            # Metallurgical recoveries (%)
            'Pb_recovery_pct': 60.0,
            'Zn_recovery_pct': 82.0,
            'Cu_recovery_pct': 80.0,
            'Ag_recovery_pct': 45.0,
            # Payable (%)
            'Pb_payable_pct': 95.0,
            'Zn_payable_pct': 82.0,
            'Cu_payable_pct': 95.0,
            'Ag_payable_pct': 95.0,
            # Treatment charges ($/t ore equivalent)
            'Pb_TC_RC_USD_t': 7.75,
            'Zn_TC_RC_USD_t': 9.35,
            'Cu_TC_RC_USD_t': 0.14,
            # Cut-off NSR
            'cutoff_NSR_USD_t': 80.0,
        }
        base.update(polymetallic_keys)

    elif mode != 'single_metal':
        raise ValueError(
            f"Unknown mode '{mode}'. "
            f"Valid options are 'single_metal' and 'polymetallic'."
        )

    return base

