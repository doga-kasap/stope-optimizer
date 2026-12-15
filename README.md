# Cut-and-Fill Stope Geometry Optimizer

A Streamlit application for preliminary design of individual cut-and-fill stopes. It searches for combinations of stope width, length and lift count that balance net present value (NPV) and unit production cost while satisfying geomechanical and operational constraints. The model supports single-metal deposits and Pb–Zn–Cu–Ag polymetallic deposits.

## Workflow

1. **NSGA-II optimisation.** Generate a Pareto front that maximises NPV and minimises production cost per tonne of run-of-mine (ROM) material. The model evaluates lift-by-lift economics, dilution, Barton Q span limits and Mathews–Potvin surface stability.
2. **TOPSIS selection.** Rank the Pareto designs using user-defined weights for NPV and unit cost. The interface starts with equal weights. The selected design may differ from the design with the highest NPV on the front.
3. **Monte Carlo risk assessment.** Hold the selected geometry fixed and use Latin hypercube sampling to vary inputs such as grades, metal prices, rock quality, costs and recoveries. Review geotechnical failure probability, the probability of negative NPV and the NPV percentiles P10, P50 and P90.

## Installation and launch

Install the Python dependencies in your environment:

```bash
python -m pip install numpy scipy pandas plotly pymoo streamlit
```

From the directory containing `streamlit_app_complete_v01.py` and the four model modules, run:

```bash
python -m streamlit run streamlit_app_complete_v01.py
```

If the files are in a `core/` directory, run `cd core` first.

## Using the app

1. Enter geometry, rock mechanics, economics and operating inputs in the sidebar.
2. Set the population size and number of generations, then click **Run NSGA-II Optimization**.
3. Adjust the NPV weight and click **Apply TOPSIS**. The unit-cost weight is calculated as one minus the NPV weight.
4. Set the uncertainty inputs and simulation count, then click **Run Monte Carlo Analysis**.
5. Download the selected design, Pareto solutions, simulation results and risk summary as CSV files.

The interface defaults to a population of 200, 300 generations and 1,000 simulations. To use the study's search and simulation counts, select 500, 450 and 10,000, respectively, and enter the case-specific model inputs. The app uses a seed of 42 for optimisation and simulation.

## Source files

| File | Purpose |
| --- | --- |
| `streamlit_app_complete_v01.py` | Streamlit interface, plots and CSV exports |
| `problem.py` | Stope geometry, stability constraints, dilution, lift economics and default inputs |
| `optimization.py` | NSGA-II search and integer repair for lift count |
| `topsis.py` | Pareto ranking and design selection |
| `monte_carlo.py` | Latin hypercube sampling, simulation and risk metrics |
| `__init__.py` | Module exports and version metadata |

## Model scope

The model screens individual stopes using empirical stability criteria. Monte Carlo inputs are sampled independently. In a realisation below the minimum safety factor, the model assumes zero ore recovery and sets NPV to the negative total cost. Risk estimates therefore depend on the chosen uncertainty inputs and the model's binary failure assumption.

## Author

Doğa Kasap, Department of Mining Engineering, Hacettepe University
