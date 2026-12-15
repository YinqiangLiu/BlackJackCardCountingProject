[README.md](https://github.com/user-attachments/files/36403552/README.md)
# BlackJackCardCountingProject# Detecting Card Counting in Blackjack

CS680 final research project for Yinqiang Liu, based on the supplied proposal
and the December 15, 2026 final-report requirements.

This package contains executed experiments, a research report, a results
notebook, trained models, raw core-session records, tests, and reproducible code.
Results come from the documented simulator, not casino observations.

## Read first

- `CS680_Final_Report.pdf`: report with the required Introduction, Background,
  Main Results, Conclusion and AI acknowledgement.
- `CS680_Blackjack_Project.ipynb`: executed notebook that explains the protocol,
  inspects the data, and reproduces tables from the measured results.
- `RUBRIC_CHECKLIST.md`: requirements and where they are addressed.
- `report/main.tex`: editable report source using the supplied `project.sty`.
- `results/`: numerical results, settings, split membership and model files.

Extract the whole ZIP before rerunning the notebook; its relative imports and
result files are located beside it. The separately delivered notebook includes
rendered outputs for immediate inspection.

## Principal findings

The original core population gives 87.53% detection for XGBoost and 98.97%
for the GRU across five training seeds, versus 34.0% for true-count correlation.
Their actual test false-alarm rates are 1.42% and 1.23%; the calibration target
was 1%, not an achieved rate to substitute for these measurements.

Fresh count-blind replay controls raise false alarms to 12.72% and 21.40%.
Adding separate replay calibration lowers their replay false alarms to about
1.23% and 0.95%, while lowering original-population detection to 59.57% and
72.50%. This is a material limitation of the unadjusted headline results.

At the $1,000 bankroll, the Kelly reference earns $3.97 per 200 table rounds
(95% bootstrap CI $1.49-$6.47). A validation-selected two-round-delay policy
earns $3.35 ($1.08-$5.68), with 8.57% GRU detection versus 15.50% for the
reference. It plays only about 2.71% of table rounds. The paired confidence
interval for retaining at least half the reference profit includes failure;
positive profit is better supported than the exact retention target.

The finite estimated games select pure strategies; mixing provides no value
gain in those matrices. Fresh empirical best-response gaps are zero, but their
bootstrap sensitivity ranges are wide, so population equilibrium is not proved.

## Environment

Measured versions and CPU details are in `results/environment.json`.
Python 3.12 was used. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Linux without a GPU, smaller wheels avoid unnecessary CUDA downloads:

```bash
python -m pip install numpy pandas scipy scikit-learn matplotlib numba pytest nbformat nbclient
python -m pip install xgboost-cpu
python -m pip install 'torch==2.5.1+cpu' --index-url https://download.pytorch.org/whl/cpu
```

On Apple Silicon, install the ordinary PyTorch and XGBoost packages. The code
uses CPU explicitly; no MPS/GPU is required. Exact floating-point results can
vary with platform and package version.

## Reproduce the complete study

Run these commands from the extracted project folder, in order:

```bash
python -m pytest -q
python run_project.py --stage prepare
python run_project.py --stage detection
python run_project.py --stage robustness
python run_project.py --stage strategy
python run_artifact_audit.py
python compute_game_uncertainty.py
python analyze_results.py
python build_report_tables.py
cd report
tectonic --keep-logs main.tex
```

With a complete TeX Live installation, `pdflatex main.tex` twice can replace
Tectonic; the report uses an explicit bibliography and does not need Biber.
The supplied `watml.sty` is retained unchanged as an optional utility bundle;
the report loads only the packages it needs and uses the original layout style.

The original run took about 17 seconds for core preparation and 494 seconds
for five-seed detector training and ablations on this execution host. Secondary
strategy analysis took about 142 seconds. These are observed run times, not
performance predictions for another machine. Temporary feature construction
can require several GB of RAM; scoring is batched to limit its memory use.

`prepare` reuses existing core data and the return model. To change the number
of groups or bankroll/rules, use a separate project copy and remove the old
generated data before running; do not silently mix results from different
configurations. The published report corresponds to the default arguments.

The ZIP excludes the large raw adaptation/held-out/replay session archives;
the scripts regenerate them exactly from documented seeds. It includes the
raw 20,000-session core dataset, all test detector scores, per-path strategic
profits/payoffs, model weights, and all aggregate tables. `run_project.py
--stage strategy` must regenerate adaptation archives before rerunning
`compute_game_uncertainty.py` if they are absent.

## Files and responsibilities

| File | Purpose |
|---|---|
| `blackjack/engine.py` | Cards, S17 basic strategy, splits/doubles, funded wagers, bankroll paths and independent return model |
| `blackjack/features.py` | Causal prefix summaries and card-observation corruption |
| `blackjack/models.py` | Prefix XGBoost, one-layer 32-unit GRU, training and inference |
| `blackjack/evaluation.py` | Session maxima, calibration, grouped intervals, stopping risk and game LPs |
| `run_project.py` | Data generation, five-seed detection/ablations, unseen policies, robustness and betting/game experiments |
| `run_artifact_audit.py` | Count-blind replay tests and separate augmented-null calibration |
| `compute_game_uncertainty.py` | Fresh payoff uncertainty and paired retention checks |
| `analyze_results.py` | Figures and paired training-seed/seed-group uncertainty |
| `build_report_tables.py` | Report quantities generated from result files |
| `tests/test_engine.py` | Eleven rule, conservation, causal-information and evaluation tests |

## Statistical choices and limits

- Core split: 12,000 training, 2,000 tuning, 2,000 calibration, 4,000 test
  sessions; all variants sharing a shoe seed stay together.
- Minimum alert prefix: 20 table rounds. Thresholds are calibrated on the
  maximum eligible score per negative session; equality does not alert.
- Baselines are deterministic. The five model seeds vary training/initialization
  on a fixed dataset, not five independently regenerated datasets.
- Confidence intervals resample complete shoe-seed groups. Sample SD over
  training seeds is a separate quantity. Stopping intervals use exact binomial
  limits for one independent session per seed and policy.
- Current outcomes and future cards never enter model inputs. At round end
  all dealt cards are revealed, including the dealer hole card.
- Betting/game/observation-error analyses use model seed 0; their exploratory
  estimates are not five-model averages.
- The sensitivity bankroll is recalibrated on new noncounters. Models remain
  trained on $1,000 sessions, so $10,000 results include distribution shift.
- All search thresholds and policy selections use validation, with distinct
  fresh test rollouts. Exact profit-retention claims require more evidence than
  positive-profit claims. No multiplicity correction is applied over the grid.
- Rounding/caps can make several nominal grid settings equivalent. They are
  retained as distinct configured policies; an LP may have nonunique solutions.

## Changes from the proposal

The core 20,000-session design, five seeds, rules, funding requirement and
train/validation/test separation were implemented. The GRU receives the same
engineered causal feature sequence as XGBoost, so its advantage is conditional
on this shared representation. The replay audit and augmented calibration were
added after the first comparison as explicitly labelled secondary analyses.
Profit was evaluated with 3,000 fresh sessions per policy per split and bankroll.
There is no GPU execution, computer vision, real-player validation, composition-
perfect Kelly policy, or unrestricted equilibrium claim.

## Before submission

The report is an AI-assisted research draft. Review the simulator, run the
notebook, verify that the interpretations match the tables, and retain an
accurate AI acknowledgement. Confirm instructor approval for the project route
and any submission-portal requirements; the supplied rubric does not specify
an upload naming convention or a mandatory code-hosting URL.

Due: **December 15, 2026**. Report weight: **30%**. Maximum: **eight pages,
excluding references**. Assessment: clarity, significance, rigor, presentation
and completeness.
