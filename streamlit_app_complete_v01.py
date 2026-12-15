"""
Cut & Fill Stope Geometry Optimizer
HYBRID: Single-Metal & Polymetallic | NSGA-II + TOPSIS + Monte Carlo

Author: Doğa Kasap
Institution: Hacettepe University Mining Engineering
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import math
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from problem import CutAndFillProblem, create_default_inputs
    from optimization import CutAndFillOptimizer
    from topsis import TOPSISSelector
    from monte_carlo import MonteCarloSimulator
except ImportError as e:
    st.error(f"❌ Import Error: {e}")
    st.stop()

st.set_page_config(page_title="Cut-and-Fill SGO", page_icon="⛏️", layout="wide")

st.markdown("""<style>
.main-header {font-size:2.5rem;font-weight:bold;color:#1f77b4;text-align:center;}
</style>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# SIDEBAR — INPUT PARAMETERS
# ══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("Input Parameters")
    tab1, tab2, tab3, tab4 = st.tabs(["Geometry", "Rock Mech.", "Economics", "Operations"])

    with tab1:
        st.subheader("Stope Dimensions")
        col1, col2 = st.columns(2)
        with col1:
            min_width  = st.number_input("Min Width (m)",   1.0, 10.0,  3.0, 0.5)
            min_length = st.number_input("Min Length (m)",  5.0, 20.0, 10.0, 1.0)
            min_lifts  = st.number_input("Min Lifts",         3,   15,    5,   1)
        with col2:
            max_width  = st.number_input("Max Width (m)",   2.0, 15.0,  8.0, 0.5)
            max_length = st.number_input("Max Length (m)", 15.0, 80.0, 50.0, 5.0)
            max_lifts  = st.number_input("Max Lifts",       4,   40,   25,   1)

        lift_height = st.number_input("Lift Height (m) — FIXED", 2.0, 6.0, 5.0, 0.5)
        help ="Lift height is a fixed parameter, user should define the size of desired ore drive height"

        st.markdown("---")
        st.subheader("Orebody Geometry")
        ore_thickness = st.number_input("Ore Thickness (m)", 1.0, 20.0, 4.0, 0.5)
        dip_angle     = st.number_input("Dip Angle (°)", 45, 90, 75, 5)
        col1, col2 = st.columns(2)
        with col1:
            ore_density   = st.number_input("Ore Density (t/m³)",   2.0, 4.0, 2.7, 0.1)
        with col2:
            waste_density = st.number_input("Waste Density (t/m³)", 2.0, 4.0, 2.5, 0.1)

    with tab2:
        st.subheader("Rock Quality")
        rock_Q  = st.number_input("Rock Q-value (Barton)", 0.1, 100.0, 10.0, 1.0,
            help="Barton Q for span check: Span_max = 2 × ESR × Q^0.4")
        Q_prime = st.number_input("Q' (Mathews modified Q)", 0.1, 100.0, 8.0, 1.0,
            help="Q' = Q × (stress reduction). Used in N' = Q'·A·B·C")
        esr     = st.number_input("ESR (Excavation Support Ratio)", 1.0, 5.0, 3.0, 0.5,
            help="ESR = 3–5 for cut-and-fill temporary openings (Barton 1974)")

        span_max_display = 2.0 * esr * rock_Q ** 0.4
        st.caption(f"▶ Max allowable span (Barton): **{span_max_display:.1f} m** "
                   f"— optimizer rejects widths > this value")

        st.markdown("---")
        st.subheader("Mathews Stability Factors")
        factor_A = st.slider("A — Stress Factor", 0.1, 1.0, 0.8, 0.05,
            help="Ratio of induced stress to UCS. A=1.0 if stress ≪ strength.")
        factor_B = st.slider("B — Joint Orientation Factor", 0.1, 1.0, 0.9, 0.05,
            help="B=0.2 (joint parallel to surface) → 1.0 (perpendicular).")

        st.markdown("---")
        st.subheader("C — Gravity Factor (from Dip Angle)")
        dip_rad       = math.radians(dip_angle)
        c_hw_computed = 2.0 + 6.0 * math.cos(dip_rad) ** 2
        c_back        = 8.0   # always horizontal in cut-and-fill

        st.latex(r"C(\delta) = 2 + 6\cos^{2}(\delta)")
        st.caption("where δ = dip of the assessed surface from horizontal")

        col1, col2 = st.columns(2)
        with col1:
            st.metric("C_back (ceiling)", f"{c_back:.2f}",
                      help="δ=0° → C=8: gravity perpendicular to horizontal back.")
        with col2:
            st.metric(f"C_hw ({dip_angle}° HW)", f"{c_hw_computed:.2f}",
                      delta=f"{c_hw_computed - 2.0:+.2f} vs vertical")

        with st.expander("C factor reference table"):
            dip_vals = [0, 30, 45, 60, 70, 75, 80, 90]
            if int(dip_angle) not in dip_vals:
                dip_vals = sorted(set(dip_vals) | {int(dip_angle)})
            c_vals = [round(2 + 6 * math.cos(math.radians(d)) ** 2, 2) for d in dip_vals]
            labels = []
            for d in dip_vals:
                if   d == 0:            labels.append("Horizontal back (C&F)")
                elif d == 90:           labels.append("Vertical wall")
                elif d == int(dip_angle): labels.append(f"← Your HW ({dip_angle}°)")
                else:                   labels.append(f"δ = {d}°")
            st.dataframe(pd.DataFrame({
                "Surface dip δ (°)": dip_vals, "C factor": c_vals, "Note": labels
            }), hide_index=True, width="stretch")

        st.markdown("---")
        fw_factor = st.slider("Footwall Stability Factor", 1.0, 1.5, 1.25, 0.05,
            help="SF_fw = SF_hw × this factor.")
        min_sf = st.number_input("Minimum Safety Factor", 1.0, 2.0, 1.3, 0.1,
            help="Minimum acceptable SF for all surfaces (typical 1.2–1.5).")

    with tab3:
        st.subheader("Deposit Type")
        deposit_type = st.radio("Select Deposit Type",
                                ["Single Metal", "Polymetallic (NSR)"],
                                help="Single: grade×price | Polymetallic: multi-metal NSR")
        st.markdown("---")

        if deposit_type == "Single Metal":
            st.subheader("Grade & Recovery")
            grade              = st.number_input("Ore Grade", 0.1, 20.0, 2.5, 0.1)
            grade_unit         = st.selectbox("Grade Unit", ['percent', 'gpt'])
            mining_recovery    = st.slider("Mining Recovery", 0.70, 0.99, 0.92, 0.01)
            dilution           = st.slider("Operational Dilution", 0.0, 0.20, 0.08, 0.01)
            backfill_reduction = st.slider("Backfill Dilution Reduction", 0.5, 1.0, 0.7, 0.05)
            proc_recovery      = st.slider("Processing Recovery", 0.70, 0.98, 0.88, 0.01)
            payability         = st.slider("Payability", 0.85, 1.0, 0.95, 0.01)

            st.markdown("---")
            st.subheader("Metal Economics")
            metal_price   = st.number_input("Metal Price ($/unit)", 100, 50000, 8500, 100)
            royalty_rate  = st.slider("Royalty Rate",  0.0, 0.15, 0.05, 0.01)
            discount_rate = st.slider("Discount Rate", 0.05, 0.25, 0.12, 0.01)

            st.markdown("---")
            st.subheader("Optional: Cut-Off Grade")
            use_cutoff = st.checkbox("Enable Cut-Off Grade Constraint", value=False)
            cutoff_grade = st.number_input("Cut-Off Grade", 0.1, 10.0, 1.5, 0.1) if use_cutoff else 0.0
            if use_cutoff:
                st.caption("Average stope grade must be ≥ cut-off")

            sm_params = {
                'stope_grade': grade, 'grade_unit': grade_unit,
                'proc_recovery': proc_recovery, 'payability': payability,
                'metal_price': metal_price, 'cutoff_grade': cutoff_grade
            }
            poly_params = None
            # Placeholders for variables used in params dict below
            Pb_grade = Zn_grade = Cu_grade = Ag_grade = 0.0

        else:  # Polymetallic
            st.subheader("Multi-Metal Grades (In-Situ)")
            col1, col2 = st.columns(2)
            with col1:
                Pb_grade = st.number_input("Pb Grade (%)", 0.0, 20.0, 4.2, 0.1)
                Zn_grade = st.number_input("Zn Grade (%)", 0.0, 30.0, 8.7, 0.1)
            with col2:
                Cu_grade = st.number_input("Cu Grade (%)", 0.0, 10.0, 0.6, 0.1)
                Ag_grade = st.number_input("Ag Grade (g/t)", 0.0, 500.0, 45.0, 1.0)

            mining_recovery    = st.slider("Mining Recovery", 0.70, 0.99, 0.92, 0.01)
            dilution           = st.slider("Operational Dilution", 0.0, 0.20, 0.08, 0.01)
            backfill_reduction = st.slider("Backfill Dilution Reduction", 0.5, 1.0, 0.7, 0.05)

            st.markdown("---")
            st.subheader("Metal Prices")
            col1, col2 = st.columns(2)
            with col1:
                Pb_price = st.number_input("Pb ($/t)",  1000,  5000, 2100,  50)
                Zn_price = st.number_input("Zn ($/t)",  1500,  5000, 2600,  50)
            with col2:
                Cu_price = st.number_input("Cu ($/t)",  5000, 15000, 8500, 100)
                Ag_price = st.number_input("Ag ($/oz)",   10.0, 50.0, 22.0,  0.5)

            st.markdown("---")
            st.subheader("Metallurgical Recoveries (%)")
            col1, col2 = st.columns(2)
            with col1:
                Pb_recovery = st.number_input("Pb Rec", 0, 98, 88, 1)
                Zn_recovery = st.number_input("Zn Rec", 0, 95, 85, 1)
            with col2:
                Cu_recovery = st.number_input("Cu Rec", 0, 90, 70, 1)
                Ag_recovery = st.number_input("Ag Rec", 0, 90, 65, 1)

            st.markdown("---")
            st.subheader("Payable (%)")
            col1, col2 = st.columns(2)
            with col1:
                Pb_payable = st.number_input("Pb Pay", 70.0, 99.0, 96.5, 0.5)
                Zn_payable = st.number_input("Zn Pay", 70.0, 98.0, 96.0, 0.5)
            with col2:
                Cu_payable = st.number_input("Cu Pay", 70.0, 99.0, 95.0, 0.5)
                Ag_payable = st.number_input("Ag Pay", 70.0, 99.0, 95.0, 0.5)

            st.markdown("---")
            st.subheader("Treatment Charges ($/t ore equivalent)")
            col1, col2, col3 = st.columns(3)
            with col1: Pb_TC_RC = st.number_input("Pb TC/RC", 0, 30, 8, 1)
            with col2: Zn_TC_RC = st.number_input("Zn TC/RC", 0, 30, 9, 1)
            with col3: Cu_TC_RC = st.number_input("Cu TC/RC", 0,  5, 0, 1)

            royalty_rate  = st.slider("Royalty Rate",  0.0, 0.15, 0.05, 0.01)
            discount_rate = st.slider("Discount Rate", 0.05, 0.25, 0.12, 0.01)

            st.markdown("---")
            st.subheader("Optional: Cut-Off NSR")
            use_cutoff = st.checkbox("Enable Cut-Off NSR", value=False)
            cutoff_NSR = st.number_input("Cut-Off NSR ($/t)", 20.0, 150.0, 55.0, 5.0) if use_cutoff else 0.0
            if use_cutoff:
                st.caption("Average stope NSR must be ≥ cut-off")

            poly_params = {
                'Pb_grade_pct': Pb_grade, 'Zn_grade_pct': Zn_grade,
                'Cu_grade_pct': Cu_grade, 'Ag_grade_gpt': Ag_grade,
                'Pb_price_USD_t': Pb_price, 'Zn_price_USD_t': Zn_price,
                'Cu_price_USD_t': Cu_price, 'Ag_price_USD_oz': Ag_price,
                'Pb_recovery_pct': Pb_recovery, 'Zn_recovery_pct': Zn_recovery,
                'Cu_recovery_pct': Cu_recovery, 'Ag_recovery_pct': Ag_recovery,
                'Pb_payable_pct': Pb_payable, 'Zn_payable_pct': Zn_payable,
                'Cu_payable_pct': Cu_payable, 'Ag_payable_pct': Ag_payable,
                'Pb_TC_RC_USD_t': float(Pb_TC_RC),
                'Zn_TC_RC_USD_t': float(Zn_TC_RC),
                'Cu_TC_RC_USD_t': float(Cu_TC_RC),
                'cutoff_NSR_USD_t': cutoff_NSR
            }
            sm_params = None
            # Placeholders for single-metal variables
            grade = grade_unit = proc_recovery = payability = metal_price = None

        st.markdown("---")
        st.subheader("Costs ($/tonne ROM)")
        mining_cost      = st.number_input("Mining OpEx",  10.0, 100.0, 35.0, 5.0)
        proc_cost        = st.number_input("Processing",    5.0,  50.0, 15.0, 2.0)
        ga_cost          = st.number_input("G&A",           2.0,  20.0,  8.0, 1.0)
        backfill_cost    = st.number_input("Backfill",      2.0,  30.0, 12.0, 1.0)
        backfill_density = st.number_input("Backfill Dens (t/m³)", 1.0, 2.5, 1.8, 0.1)

    with tab4:
        st.subheader("Cycle Time")
        blast_days = st.number_input("Blast (days)",   0.5,  3.0,  1.0, 0.5)
        muck_rate  = st.number_input("Mucking (tpd)",  100, 2000,  500,  50)
        fill_rate  = st.number_input("Backfill (tpd)", 100, 1000,  300,  50)
        cure_days  = st.number_input("Cure (days)",      3,   14,    5,   1)

        st.markdown("---")
        st.subheader("Time Costs ($/day)")
        vent_cost  = st.number_input("Ventilation", 100, 2000,  500,  50)
        equip_cost = st.number_input("Equipment",   200, 3000, 1000, 100)
        super_cost = st.number_input("Supervision", 200, 2000,  800, 100)

        st.markdown("---")
        st.subheader("Development")
        level_interval = st.number_input("Level Interval (m)",    10,      40,     20,   5)
        dev_cost       = st.number_input("Dev Cost/Level ($)", 10000, 200000,  50000, 10000)
        lift_setup     = st.number_input("Lift Setup ($)",      1000,  20000,   5000,  1000)
        bf_capacity    = st.number_input("Backfill Cap (t)",  100000, 10000000, 1000000, 100000)

# ══════════════════════════════════════════════════════════════════
# BUILD PARAMS DICT
# ══════════════════════════════════════════════════════════════════
params = {
    'min_width': min_width, 'max_width': max_width,
    'min_length': min_length, 'max_length': max_length,
    'min_num_lifts': min_lifts, 'max_num_lifts': max_lifts,
    'lift_height': lift_height, 'ore_thickness': ore_thickness,
    'dip_angle': dip_angle, 'ore_density': ore_density,
    'waste_density': waste_density, 'mining_recovery': mining_recovery,
    'dilution_factor': dilution, 'backfill_dilution_reduction': backfill_reduction,
    'royalty_rate': royalty_rate, 'discount_rate': discount_rate,
    'mining_opex_cost': mining_cost, 'proc_cost': proc_cost, 'ga_cost': ga_cost,
    'backfill_cost_per_tonne': backfill_cost, 'backfill_density': backfill_density,
    'blast_time_days': blast_days, 'mucking_rate_tpd': muck_rate,
    'backfill_rate_tpd': fill_rate, 'backfill_cure_days': cure_days,
    'ventilation_cost_per_day': vent_cost, 'equipment_standby_per_day': equip_cost,
    'supervision_per_day': super_cost, 'level_interval': level_interval,
    'development_cost_per_level': dev_cost, 'lift_setup_cost': lift_setup,
    'total_backfill_capacity_tonnes': bf_capacity,
    'rock_Q_value': rock_Q, 'Q_prime_Mathews': Q_prime, 'esr': esr,
    'factor_A_Mathews': factor_A, 'factor_B_Mathews': factor_B,
    'factor_C_back': c_back, 'factor_C_hw': c_hw_computed,
    'footwall_stability_factor': fw_factor, 'min_safety_factor': min_sf,
}
if sm_params:
    params.update(sm_params)
if poly_params:
    params.update(poly_params)

# ══════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════
def extract_best_solution(X, F, w_npv, current_params):
    """Run TOPSIS with given weights and return full solution dict."""
    weights   = np.array([w_npv, 1.0 - w_npv])
    selector  = TOPSISSelector(weights=weights)
    best_idx, closeness = selector.select(F)

    best_x  = X[best_idx]
    width   = float(best_x[0])
    length  = float(best_x[1])
    n_lifts = int(np.round(best_x[2]))
    height  = n_lifts * current_params['lift_height']

    problem   = CutAndFillProblem(current_params)
    stability = problem.calculate_surface_stability(width, length, height)
    economics = problem.calculate_total_npv(width, length, n_lifts)

    ore_rec = (
        economics['total_ore_tonnage'] / economics['total_rom_tonnage'] * 100
        if economics['total_rom_tonnage'] > 0 else 0.0
    )

    return {
        'width':             width,
        'length':            length,
        'n_lifts':           n_lifts,
        'height':            height,
        'npv':               economics['npv'],
        'unit_cost':         economics['unit_cost'],
        'total_rom':         economics['total_rom_tonnage'],
        'total_ore':         economics['total_ore_tonnage'],
        'ore_recovery_pct':  ore_rec,
        'average_NSR_USD_t': economics['average_NSR_USD_t'],
        'total_time_days':   economics['cumulative_time'],
        'sf_back':           stability['sf_back'],
        'sf_hw':             stability['sf_hw'],
        'sf_fw':             stability['sf_fw'],
        'sf_controlling':    stability['sf_controlling'],
        'topsis_closeness':  float(closeness[best_idx]),
        'topsis_rank':       1,
    }, int(best_idx), closeness


def build_pareto_dataframe(X, F, current_params):
    """Build full Pareto CSV with TOPSIS ranks (equal weights) and stability."""
    selector  = TOPSISSelector(weights=np.array([0.5, 0.5]))
    _, closeness = selector.select(F)
    # rank array: rank[i] = rank of solution i  (1 = best)
    rank_order = np.argsort(-closeness)
    ranks      = np.empty(len(closeness), dtype=int)
    ranks[rank_order] = np.arange(1, len(closeness) + 1)

    problem = CutAndFillProblem(current_params)
    rows = []
    for i in range(len(X)):
        w   = float(X[i, 0])
        l   = float(X[i, 1])
        n   = int(np.round(X[i, 2]))
        h   = n * current_params['lift_height']
        npv = float(-F[i, 0])
        uc  = float(F[i, 1])
        stab = problem.calculate_surface_stability(w, l, h)
        rows.append({
            'TOPSIS_Rank':     int(ranks[i]),
            'Closeness':       round(float(closeness[i]), 4),
            'Width_m':         round(w, 2),
            'Length_m':        round(l, 2),
            'Lifts':           n,
            'Height_m':        round(h, 2),
            'NPV_USD':         round(npv, 0),
            'Unit_Cost_USD_t': round(uc, 2),
            'SF_Back':         round(stab['sf_back'], 3),
            'SF_HW':           round(stab['sf_hw'], 3),
            'SF_FW':           round(stab['sf_fw'], 3),
            'SF_Controlling':  round(stab['sf_controlling'], 3),
        })
    return pd.DataFrame(rows).sort_values('TOPSIS_Rank').reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════
# MAIN AREA
# ══════════════════════════════════════════════════════════════════
st.markdown('<div class="main-header">Cut-and-Fill Stope Geometry Optimizer</div>',
            unsafe_allow_html=True)

if deposit_type == "Single Metal":
    st.info(f"**Mode:** Single Metal — {grade} {grade_unit}")
else:
    st.info(f"**Mode:** Polymetallic NSR — "
            f"Pb {Pb_grade}%  |  Zn {Zn_grade}%  |  "
            f"Cu {Cu_grade}%  |  Ag {Ag_grade} g/t")

st.markdown("---")

# ─── Optimization ────────────────────────────────────────────────
st.markdown("### Optimization Settings")
col1, col2, col3 = st.columns([2, 2, 3])
with col1:
    pop_size = st.number_input("Population Size", 50, 500, 200, 50)
with col2:
    n_gen = st.number_input("Generations", 50, 500, 300, 50)
with col3:
    st.write("")
    st.write("")
    run_btn = st.button("Run NSGA-II Optimization",
                        type="primary", width="stretch")

if run_btn:
    with st.spinner("Running NSGA-II… this may take a minute."):
        try:
            opt = CutAndFillOptimizer(params)
            res = opt.optimize(
                population_size=pop_size, n_generations=n_gen,
                seed=42, verbose=False
            )
            st.session_state['pareto_X']     = res.X
            st.session_state['pareto_F']     = res.F
            st.session_state['opt_params']   = params.copy()
            st.session_state['deposit_type'] = deposit_type
            # Clear stale results from a previous run
            for key in ('best_solution', 'best_idx', 'w_npv', 'mc_result', 'pareto_csv_cache'):
                st.session_state.pop(key, None)
            st.success(f"Optimization complete — "
                       f"{len(res.X)} Pareto-optimal solutions found.")
        except Exception as e:
            st.error(f"Optimization failed: {e}")

# ─── Pareto Front ────────────────────────────────────────────────
if 'pareto_X' in st.session_state:
    X            = st.session_state['pareto_X']
    F            = st.session_state['pareto_F']
    saved_params = st.session_state['opt_params']
    dep_type     = st.session_state.get('deposit_type', deposit_type)

    st.markdown("---")
    st.markdown("### Pareto Front")
    st.caption(f"{len(X)} non-dominated solutions. "
               "Each point represents a valid stope geometry. "
               "Apply TOPSIS below to identify the best trade-off.")

    NPV_all  = -F[:, 0]
    Cost_all =  F[:, 1]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=NPV_all, y=Cost_all,
        mode='markers', name='Pareto solutions',
        marker=dict(size=8, color='steelblue', opacity=0.7),
        hovertemplate='NPV: $%{x:,.0f}<br>Unit Cost: $%{y:.2f}/t<extra></extra>'
    ))
    if 'best_solution' in st.session_state:
        bs = st.session_state['best_solution']
        fig.add_trace(go.Scatter(
            x=[bs['npv']], y=[bs['unit_cost']],
            mode='markers', name='TOPSIS selection',
            marker=dict(size=16, color='crimson', symbol='star',
                        line=dict(width=1, color='darkred')),
            hovertemplate=(
                'SELECTED<br>NPV: $%{x:,.0f}<br>'
                'Cost: $%{y:.2f}/t<extra></extra>'
            )
        ))
    fig.update_layout(
        title='Pareto Front: NPV vs Unit Cost',
        xaxis_title='NPV (USD)',
        yaxis_title='Unit Cost ($/t ROM)',
        height=420,
        legend=dict(x=0.01, y=0.99),
        margin=dict(l=60, r=20, t=50, b=50)
    )
    st.plotly_chart(fig, width="stretch")

    # ─── TOPSIS Panel ────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### TOPSIS Multi-Criteria Selection")
    st.caption(
        "Adjust the weights to reflect your priorities, then click "
        "**Apply TOPSIS Selection**. "
        "The starred point on the Pareto front will update accordingly."
    )

    col_topsis1, col_topsis2 = st.columns([4, 1])
    with col_topsis1:
        w_npv = st.slider(
            "← Prioritise Low Cost  |  Prioritise High NPV →",
            min_value=0.10, max_value=0.90,
            value=float(st.session_state.get('w_npv', 0.50)),
            step=0.05,
            key='topsis_slider'
        )
        st.caption(f"NPV weight: **{w_npv:.2f}**  —  "
                   f"Unit Cost weight: **{1.0 - w_npv:.2f}**")
    with col_topsis2:
        st.write("")
        st.write("")
        apply_btn = st.button("Apply TOPSIS",
                              type="primary", width="stretch")

    if apply_btn:
        with st.spinner("Selecting best solution…"):
            best_sol, best_idx, closeness = extract_best_solution(
                X, F, w_npv, saved_params
            )
        st.session_state['best_solution'] = best_sol
        st.session_state['best_idx']      = best_idx
        st.session_state['w_npv']         = w_npv
        st.success(
            f"Solution #{best_idx + 1} selected  "
            f"(TOPSIS closeness = {best_sol['topsis_closeness']:.4f})"
        )
        st.rerun()

# ─── Best Solution Results ───────────────────────────────────────
if 'best_solution' in st.session_state:
    best         = st.session_state['best_solution']
    saved_params = st.session_state['opt_params']
    dep_type     = st.session_state.get('deposit_type', deposit_type)

    st.markdown("---")
    st.markdown("### Best Solution")

    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("NPV",        f"${best['npv']:,.0f}")
    with col2: st.metric("Unit Cost",  f"${best['unit_cost']:.2f}/t")
    with col3: st.metric("ROM Tonnes", f"{best['total_rom']:,.0f} t")
    with col4: st.metric("Duration",   f"{best['total_time_days']:.0f} days")

    if dep_type == "Polymetallic (NSR)":
        col1, col2, col3 = st.columns(3)
        with col1: st.metric("Ore Tonnes",   f"{best['total_ore']:,.0f} t")
        with col2: st.metric("Ore Recovery", f"{best['ore_recovery_pct']:.1f}%")
        with col3: st.metric("Avg NSR",      f"${best['average_NSR_USD_t']:.2f}/t")

    st.markdown("#### Stope Dimensions")
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("Width",  f"{best['width']:.2f} m")
    with col2: st.metric("Length", f"{best['length']:.2f} m")
    with col3: st.metric("Lifts",  f"{best['n_lifts']}")
    with col4: st.metric("Height", f"{best['height']:.2f} m")

    st.markdown("#### Geomechanical Stability")
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("SF Back", f"{best['sf_back']:.3f}")
    with col2: st.metric("SF HW",   f"{best['sf_hw']:.3f}")
    with col3: st.metric("SF FW",   f"{best['sf_fw']:.3f}")
    with col4:
        flag = "✅" if best['sf_controlling'] >= saved_params['min_safety_factor'] else "❌"
        st.metric("SF Controlling", f"{best['sf_controlling']:.3f} {flag}")

    # ─── Downloads ───────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Downloads")

    # Best solution CSV
    best_row = {
        'Width_m':            best['width'],
        'Length_m':           best['length'],
        'Lifts':              best['n_lifts'],
        'Height_m':           best['height'],
        'NPV_USD':            round(best['npv'], 0),
        'Unit_Cost_USD_t':    round(best['unit_cost'], 2),
        'ROM_Tonnes':         round(best['total_rom'], 0),
        'Ore_Tonnes':         round(best['total_ore'], 0),
        'Ore_Recovery_pct':   round(best['ore_recovery_pct'], 1),
        'Avg_NSR_USD_t':      round(best['average_NSR_USD_t'], 2),
        'Duration_days':      round(best['total_time_days'], 0),
        'SF_Back':            round(best['sf_back'], 3),
        'SF_HW':              round(best['sf_hw'], 3),
        'SF_FW':              round(best['sf_fw'], 3),
        'SF_Controlling':     round(best['sf_controlling'], 3),
        'TOPSIS_Closeness':   round(best['topsis_closeness'], 4),
    }
    best_df = pd.DataFrame([best_row])

    # Pareto CSV — build once per session
    if 'pareto_csv_cache' not in st.session_state:
        with st.spinner("Building full Pareto table…"):
            pareto_df = build_pareto_dataframe(
                st.session_state['pareto_X'],
                st.session_state['pareto_F'],
                saved_params
            )
        st.session_state['pareto_csv_cache'] = pareto_df
    else:
        pareto_df = st.session_state['pareto_csv_cache']

    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        st.download_button(
            "Download Best Solution (CSV)",
            best_df.to_csv(index=False),
            "best_solution.csv", "text/csv",
            width="stretch"
        )
    with col_dl2:
        st.download_button(
            f"Download All {len(pareto_df)} Pareto Solutions (CSV)",
            pareto_df.to_csv(index=False),
            "pareto_solutions.csv", "text/csv",
            width="stretch"
        )

    with st.expander("Preview top 10 Pareto solutions"):
        st.dataframe(pareto_df.head(10), width="stretch", hide_index=True)

    # ─── Monte Carlo ─────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Monte Carlo Risk Analysis")
    st.caption(
        "Samples key uncertain parameters (grades, prices, costs) from normal "
        "distributions using Latin Hypercube Sampling. Runs the full NPV and "
        "stability model for each sample to build a risk distribution."
    )

    with st.expander("Monte Carlo Settings", expanded=True):
        mc_c1, mc_c2 = st.columns(2)
        with mc_c1:
            n_sims = st.select_slider(
                "Number of Simulations",
                options=[500, 1000, 2000, 5000, 10000],
                value=1000
            )
            grade_unc = st.slider("Grade Uncertainty (±% of mean)",      5, 40, 20, 5,
                help="Applies to all metal grades (Pb, Zn, Cu, Ag).")
            price_unc = st.slider("Price Uncertainty (±% of mean)",      5, 40, 15, 5,
                help="Applies to all metal prices.")
            q_unc     = st.slider("Rock Q Uncertainty (±% of mean)",     5, 50, 25, 5,
                help="Barton Q controls the Mathews stability number N' and therefore "
                     "SF. Including Q uncertainty is essential for meaningful "
                     "geotechnical failure probability estimates.")
        with mc_c2:
            cost_unc = st.slider("Cost Uncertainty (±% of mean)",        5, 30, 10, 5,
                help="Applies to mining OpEx and processing cost.")
            rec_unc  = st.slider("Recovery Uncertainty (±% of mean)",    2, 15,  5, 1,
                help="Applies to metallurgical recoveries.")

        run_mc_btn = st.button("Run Monte Carlo Analysis", type="primary")

    if run_mc_btn:
        # rock_Q_value drives the Barton span constraint (g2).
        # Q_prime_Mathews drives N' → HR_max → SF — this is what makes
        # geotechnical failure probability respond to rock quality uncertainty.
        # Both are sampled with the same percentage because they express the
        # same underlying rock quality, just in different empirical frameworks.
        if dep_type == "Polymetallic (NSR)":
            mc_uncertainties = {
                'Pb_grade_pct':    float(grade_unc),
                'Zn_grade_pct':    float(grade_unc),
                'Cu_grade_pct':    float(grade_unc),
                'Ag_grade_gpt':    float(grade_unc),
                'Pb_price_USD_t':  float(price_unc),
                'Zn_price_USD_t':  float(price_unc),
                'Cu_price_USD_t':  float(price_unc),
                'Ag_price_USD_oz': float(price_unc),
                'mining_opex_cost': float(cost_unc),
                'proc_cost':        float(cost_unc),
                'Pb_recovery_pct':  float(rec_unc),
                'Zn_recovery_pct':  float(rec_unc),
                'rock_Q_value':     float(q_unc),    # Barton span constraint
                'Q_prime_Mathews':  float(q_unc),    # Mathews N' → SF
            }
        else:
            mc_uncertainties = {
                'stope_grade':      float(grade_unc),
                'metal_price':      float(price_unc),
                'mining_opex_cost': float(cost_unc),
                'proc_cost':        float(cost_unc),
                'rock_Q_value':     float(q_unc),    # Barton span constraint
                'Q_prime_Mathews':  float(q_unc),    # Mathews N' → SF
            }

        # Pre-flight: ensure every uncertainty key exists in saved_params.
        # MonteCarloSimulator.generate_lhs_samples() does a direct key lookup
        # on baseline_params for each key in the uncertainties dict.
        missing = [k for k in mc_uncertainties if k not in saved_params]
        if missing:
            st.error(
                f"Monte Carlo cannot run: the following parameters are missing "
                f"from the saved optimisation params: {missing}. "
                f"Please re-run the optimisation with the current settings first."
            )
            st.stop()

        baseline_design = {
            'width':   best['width'],
            'length':  best['length'],
            'n_lifts': best['n_lifts'],
            'height':  best['height'],
        }

        with st.spinner(f"Running {n_sims:,} simulations…"):
            try:
                mc_sim    = MonteCarloSimulator(baseline_design, saved_params)
                mc_result = mc_sim.run(
                    n_simulations=n_sims,
                    uncertainties=mc_uncertainties,
                    seed=42, verbose=False
                )
                st.session_state['mc_result'] = mc_result
                st.success("Monte Carlo complete.")
            except Exception as e:
                st.error(f"Monte Carlo failed: {e}")

    # Display MC results
    if 'mc_result' in st.session_state:
        mc = st.session_state['mc_result']

        st.markdown("#### Risk Metrics")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            icon = "🔴" if mc.prob_failure > 20 else ("🟡" if mc.prob_failure > 10 else "🟢")
            st.metric(f"{icon} P(Geotechnical Failure)",
                      f"{mc.prob_failure:.1f}%",
                      help="% of simulations where SF_controlling < min_SF")
        with col2:
            icon = "🔴" if mc.prob_loss > 30 else ("🟡" if mc.prob_loss > 15 else "🟢")
            st.metric(f"{icon} P(Economic Loss)",
                      f"{mc.prob_loss:.1f}%",
                      help="% of simulations where NPV < 0")
        with col3:
            icon = "🔴" if mc.prob_subgrade > 30 else ("🟡" if mc.prob_subgrade > 15 else "🟢")
            st.metric(f"{icon} P(Sub-Grade)",
                      f"{mc.prob_subgrade:.1f}%",
                      help="% of simulations where average NSR/grade < cut-off")
        with col4:
            st.metric("Expected NPV (mean)", f"${mc.expected_npv:,.0f}")

        st.markdown("#### NPV Percentiles")
        col1, col2, col3 = st.columns(3)
        with col1: st.metric("P10 — Conservative", f"${mc.p10_npv:,.0f}",
                             help="10th percentile of NPV distribution")
        with col2: st.metric("P50 — Median",       f"${mc.p50_npv:,.0f}")
        with col3: st.metric("P90 — Optimistic",   f"${mc.p90_npv:,.0f}",
                             help="90th percentile of NPV distribution")

        # NPV histogram
        fig_mc = go.Figure()
        fig_mc.add_trace(go.Histogram(
            x=mc.sim_npv, nbinsx=60,
            marker_color='steelblue', opacity=0.75,
            name='Simulated NPV'
        ))
        for val, lbl, col in [
            (mc.p10_npv,     'P10 (conservative)', 'crimson'),
            (mc.p90_npv,     'P90 (optimistic)',    'seagreen'),
            (mc.expected_npv, 'Mean',               'navy'),
        ]:
            fig_mc.add_vline(x=val, line_color=col, line_width=2, line_dash='dash',
                             annotation_text=f" {lbl}: ${val:,.0f}",
                             annotation_position="top right",
                             annotation_font_color=col)
        fig_mc.add_vline(x=0, line_color='black', line_width=1.5,
                         annotation_text=" Break-even",
                         annotation_position="top left")
        fig_mc.update_layout(
            title=f"NPV Distribution — {mc.n_simulations:,} Simulations",
            xaxis_title="NPV (USD)", yaxis_title="Frequency",
            height=400, showlegend=False, bargap=0.05
        )
        st.plotly_chart(fig_mc, width="stretch")

        # SF histogram
        fig_sf = go.Figure()
        fig_sf.add_trace(go.Histogram(
            x=mc.sim_sf, nbinsx=40,
            marker_color='darkorange', opacity=0.75,
            name='Simulated SF'
        ))
        fig_sf.add_vline(
            x=saved_params['min_safety_factor'],
            line_color='crimson', line_width=2, line_dash='dash',
            annotation_text=f" Min SF = {saved_params['min_safety_factor']}",
            annotation_position="top right"
        )
        fig_sf.update_layout(
            title="Safety Factor Distribution (Controlling Surface)",
            xaxis_title="SF Controlling", yaxis_title="Frequency",
            height=350, showlegend=False
        )
        st.plotly_chart(fig_sf, width="stretch")

        # ── Distribution CSV exports ──────────────────────────────────────
        # The histograms above show shape but hide the exact numbers needed
        # for Table 4.11 and for reproducing the figures in external tools.
        # Two CSVs are offered: one row per simulation for NPV + SF, and a
        # summary statistics table matching Table 4.11 in the thesis.
        st.markdown("#### 📥 Export Simulation Data")
        st.caption(
            "Download the raw simulation output for external analysis, "
            "figure reproduction, or verification of the thesis tables."
        )

        import numpy as np

        # ── Build raw distributions dataframe ────────────────────────────
        # One row per simulation.  Columns kept minimal so the file is
        # readable without knowing the full model internals.
        raw_df = pd.DataFrame({
            'Simulation':        np.arange(1, mc.n_simulations + 1),
            'NPV_USD':           mc.sim_npv.round(0).astype(int),
            'SF_Controlling':    np.round(mc.sim_sf, 6),
            'NSR_USD_per_t':     np.round(mc.sim_NSR, 4),
            'Ore_Recovery_pct':  np.round(mc.sim_ore_recovery, 4),
            'Geotechnical_Fail': (mc.sim_sf < saved_params['min_safety_factor']).astype(int),
            'Economic_Loss':     (mc.sim_npv < 0).astype(int),
            'Subgrade':          (mc.sim_NSR < saved_params.get('cutoff_NSR_USD_t',
                                  saved_params.get('cutoff_grade', 0))).astype(int),
        })
        # Add sampled input columns so users can cross-check sensitivity
        if hasattr(mc, 'sim_Zn_grade'):
            raw_df['Zn_Grade_sampled_pct']    = np.round(mc.sim_Zn_grade, 4)
            raw_df['Zn_Price_sampled_USD_t']  = np.round(mc.sim_Zn_price, 2)
            raw_df['Q_prime_sampled']         = np.round(mc.sim_Q,        4)

        # ── Build summary statistics dataframe ───────────────────────────
        # Mirrors Table 4.11 exactly so readers can verify.
        npv_arr = mc.sim_npv
        sf_arr  = mc.sim_sf
        pcts    = [5, 10, 25, 50, 75, 90, 95]
        npv_pct = np.percentile(npv_arr, pcts)
        sf_pct  = np.percentile(sf_arr,  pcts)

        # Build summary as a list of dicts so each row has its own types.
        # Using None (not '') for empty cells prevents PyArrow type-inference
        # errors when Streamlit tries to render or serialize the DataFrame.
        summary_rows = [
            {'Statistic': 'Minimum',
             'NPV_USD': int(np.min(npv_arr)),
             'SF_Controlling': round(float(np.min(sf_arr)), 4)},
            {'Statistic': 'P5',
             'NPV_USD': int(npv_pct[0]),
             'SF_Controlling': round(float(sf_pct[0]), 4)},
            {'Statistic': 'P10 (Conservative)',
             'NPV_USD': int(npv_pct[1]),
             'SF_Controlling': round(float(sf_pct[1]), 4)},
            {'Statistic': 'P25',
             'NPV_USD': int(npv_pct[2]),
             'SF_Controlling': round(float(sf_pct[2]), 4)},
            {'Statistic': 'P50 (Median)',
             'NPV_USD': int(npv_pct[3]),
             'SF_Controlling': round(float(sf_pct[3]), 4)},
            {'Statistic': 'P75',
             'NPV_USD': int(npv_pct[4]),
             'SF_Controlling': round(float(sf_pct[4]), 4)},
            {'Statistic': 'P90 (Optimistic)',
             'NPV_USD': int(npv_pct[5]),
             'SF_Controlling': round(float(sf_pct[5]), 4)},
            {'Statistic': 'P95',
             'NPV_USD': int(npv_pct[6]),
             'SF_Controlling': round(float(sf_pct[6]), 4)},
            {'Statistic': 'Maximum',
             'NPV_USD': int(np.max(npv_arr)),
             'SF_Controlling': round(float(np.max(sf_arr)), 4)},
            {'Statistic': 'Mean',
             'NPV_USD': int(np.mean(npv_arr)),
             'SF_Controlling': round(float(np.mean(sf_arr)), 4)},
            {'Statistic': 'Std Dev',
             'NPV_USD': int(np.std(npv_arr)),
             'SF_Controlling': round(float(np.std(sf_arr)), 4)},
            {'Statistic': 'P10–P90 Spread',
             'NPV_USD': int(npv_pct[5] - npv_pct[1]),
             'SF_Controlling': round(float(sf_pct[5] - sf_pct[1]), 4)},
            # Separator row — None keeps all columns the same dtype (float/int)
            {'Statistic': '---',
             'NPV_USD': None,
             'SF_Controlling': None},
            {'Statistic': 'P(Geotechnical Failure) %',
             'NPV_USD': round(mc.prob_failure, 4),
             'SF_Controlling': None},
            {'Statistic': 'P(Economic Loss) %',
             'NPV_USD': round(mc.prob_loss, 4),
             'SF_Controlling': None},
            {'Statistic': 'P(Sub-Grade) %',
             'NPV_USD': round(mc.prob_subgrade, 4),
             'SF_Controlling': None},
            {'Statistic': 'N Simulations',
             'NPV_USD': float(mc.n_simulations),
             'SF_Controlling': None},
            {'Statistic': 'Seed',
             'NPV_USD': 42.0,
             'SF_Controlling': None},
        ]
        summary_df = pd.DataFrame(summary_rows)
        # Ensure numeric columns are float64 throughout — Arrow handles
        # float64 with nulls (None) correctly; mixed int/None needs float.
        summary_df['NPV_USD']        = pd.to_numeric(summary_df['NPV_USD'],        errors='coerce')
        summary_df['SF_Controlling'] = pd.to_numeric(summary_df['SF_Controlling'], errors='coerce')

        dl_c1, dl_c2 = st.columns(2)
        with dl_c1:
            st.download_button(
                label="📊 Download Raw Distributions (CSV)",
                data=raw_df.to_csv(index=False),
                file_name=f"mc_distributions_{mc.n_simulations}sims.csv",
                mime="text/csv",
                help=(
                    f"One row per simulation ({mc.n_simulations:,} rows). "
                    "Columns: NPV, SF, NSR, ore recovery, failure flags, "
                    "and sampled Zn grade/price/Q' values."
                ),
            )
        with dl_c2:
            st.download_button(
                label="📋 Download Summary Statistics (CSV)",
                data=summary_df.to_csv(index=False),
                file_name=f"mc_summary_{mc.n_simulations}sims.csv",
                mime="text/csv",
                help=(
                    "Summary statistics table (Table 4.11). "
                    "NPV percentiles P5–P95, mean, std, spread, "
                    "and all three risk probability metrics."
                ),
            )

        # Preview of summary in app
        with st.expander("Preview Summary Statistics", expanded=False):
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

else:
    if 'pareto_X' not in st.session_state:
        st.info("Configure parameters in the sidebar, then click "
                "**Run NSGA-II Optimization**.")
    else:
        st.info("Optimization complete. Set TOPSIS weights above and click "
                "**Apply TOPSIS Selection** to view results.")

st.markdown("---")
st.caption("C&F Stope Geometry Optimizer  |  "
           "Hacettepe University Mining Engineering  |  "
           "NSGA-II + TOPSIS + Monte Carlo")