# Heart Disease Predictor

[![tests](https://github.com/Kostub17/Heart-Disease-Predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/Kostub17/Heart-Disease-Predictor/actions/workflows/tests.yml)

Predicting self-reported heart disease from 17 health survey answers (CDC BRFSS 2020, 301,717 people), with a leakage-free pipeline, calibrated risks, 95% confidence intervals on every result, a fairness audit, and model explanations.

**Headline result.** XGBoost reaches a test PR-AUC of **0.350** (95% CI 0.338–0.363) against a no-skill baseline of 0.090, and a ROC-AUC of **0.837** (0.832–0.842). At a cutoff chosen on training data to catch 80% of cases, it catches **79.3%** of cases in the test set while flagging 32% of people. 22% of the people it flags have heart disease, about 2.5 times the 9% base rate.

## Contents

- [Data](#data)
- [Method](#method)
- [Results](#results)
- [Calibration](#calibration)
- [Fairness](#fairness)
- [What the models learned](#what-the-models-learned)
- [Limitations](#limitations)
- [How the project evolved](#how-the-project-evolved)
- [How to run](#how-to-run)
- [Project structure](#project-structure)

## Data

[Personal Key Indicators of Heart Disease](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease) (Kaggle), a cleaned extract of the CDC's 2020 Behavioral Risk Factor Surveillance System telephone survey. The target is whether a respondent ever reported coronary heart disease or a heart attack. The features are:
- **Demographics:** age band, sex, race
- **Medical history:** stroke, diabetes, kidney disease, asthma, skin cancer
- **Health status:** self-rated general health, difficulty walking, days of poor physical or mental health, BMI
- **Habits:** smoking, heavy drinking, physical activity, sleep

Size:

- 319,795 rows; 18,078 exact duplicates removed before splitting, leaving 301,717
- 9.0% have heart disease
- Split 80/20, stratified: 241,373 training rows, 60,344 test rows (5,452 cases)

![Heart disease rate by age group and by self-rated general health](figures/eda_age_health.png)

## Method

Each design choice exists to keep the test set honest:

1. **Split first.** Duplicates are removed, then the test set is held out before anything is learned from the data. It keeps the real 9% rate; nothing is resampled.
2. **Preprocessing inside the model pipeline.** Scaling and one-hot encoding are fitted inside a scikit-learn `Pipeline`, so cross-validation refits them on each training fold.
3. **Class imbalance through weights, not resampling.** Logistic regression, random forest and XGBoost weight each case about 10 times a non-case (XGBoost through sample weights computed at fit time). KNN is unweighted.
4. **Tuning.** Four models, each tuned by randomized search: 20 settings × 5-fold stratified cross-validation, scored by PR-AUC (better than ROC-AUC when the outcome is rare).
5. **Every choice is made on training data.** Out-of-fold predictions (each training row predicted by a model that never saw it) are used to:
   - choose the best model, by cross-validation score
   - set the decision cutoff: the highest cutoff that catches 80% of cases
   - fit the isotonic calibration that turns scores into risks

   The test set is used once, only to score.
6. **Uncertainty.** 1,000 bootstrap resamples of the test set give a 95% interval for every metric. Model differences use a paired bootstrap (both models scored on the same resamples).
7. **Fairness and explanations.** Metrics are computed per sex, race and age band, with intervals. Logistic regression odds ratios have robust (sandwich) standard errors, checked against a bootstrap that refits the model 100 times. XGBoost's SHAP values are exact (TreeSHAP).

## Results

Test set (60,344 people), 95% bootstrap intervals:

| Model | PR-AUC | ROC-AUC | CV PR-AUC (training) | Brier skill (calibrated) |
|---|---|---|---|---|
| **XGBoost** | **0.350** [0.338, 0.363] | **0.837** [0.832, 0.842] | 0.355 ± 0.007 | 0.162 [0.154, 0.170] |
| Logistic regression | 0.345 [0.333, 0.358] | 0.832 [0.827, 0.838] | 0.350 ± 0.007 | 0.157 [0.150, 0.166] |
| Random forest | 0.345 [0.333, 0.358] | 0.834 [0.829, 0.839] | 0.349 ± 0.007 | 0.158 [0.150, 0.166] |
| KNN | 0.324 [0.312, 0.336] | 0.824 [0.819, 0.830] | 0.329 ± 0.006 | 0.145 [0.138, 0.153] |
| No-skill baseline | 0.090 | 0.500 | | 0 |

- **XGBoost is best, but only just.** Paired bootstrap against logistic regression:
  - PR-AUC +0.005 [0.002, 0.009]
  - ROC-AUC +0.004 [0.003, 0.005]

  Both differences are significant but small. A logistic regression with good preprocessing gets almost all of the way.
- **No overfitting to tuning.** Test scores match the cross-validation scores from training (0.350 vs. 0.355 for XGBoost).
- **The cutoff carries over.** Cutoffs chosen on training data hit their targets on the test set within 1 point for every model.

![Test PR-AUC and ROC-AUC for each model, and the paired difference from XGBoost](figures/performance_model_comparison.png)

**The trade-off.** Catching more cases means flagging more people. XGBoost, with cutoffs chosen on training data and results on the test set:

| Target: share of cases caught | Caught on test | People flagged | Flagged who have it (precision) | Risk at the cutoff |
|---|---|---|---|---|
| 70% | 69.7% | 24.3% | 25.9% | 13.1% |
| **80%** | **79.3%** | **32.2%** | **22.3%** | **10.0%** |
| 90% | 89.6% | 45.3% | 17.9% | 4.9% |
| 95% | 95.0% | 56.8% | 15.1% | 2.5% |

At the 80% target, 97.2% of the people not flagged are free of heart disease.

![People flagged and precision at each share of cases caught](figures/performance_tradeoff.png)

## Calibration

Class weights inflate the raw scores. On average XGBoost's raw score overstates risk by 26 points (ECE 0.263), and its Brier skill is −1.07: worse than predicting 9% for everyone. Isotonic calibration, fitted on the out-of-fold training predictions, fixes this:
- ECE drops to 0.001
- Brier skill rises to +0.16

The same holds for logistic regression and random forest. KNN, trained without weights, is close to calibrated already (ECE 0.008).

![Predicted risk vs. actual rate before and after calibration, for each model](figures/calibration_reliability.png)

## Fairness

At one shared cutoff (XGBoost, about 10% calibrated risk):

| Group | Cases in test set | Heart disease rate | Cases caught | Healthy people flagged |
|---|---|---|---|---|
| Everyone | 5,452 | 9.0% | 79.3% | 27.5% |
| Women | 2,238 | 7.0% | 71.0% [69.1, 72.8] | 21.6% |
| Men | 3,214 | 11.4% | 85.1% [83.9, 86.3] | 34.5% |
| Hispanic | 308 | 5.8% | 64.6% [59.1, 69.6] | 15.3% |
| Asian | 61 | 3.8% | 50.8% [38.5, 64.2] | 6.3% |
| Ages 18–39 | 171 | 1.2% | 15.2% [10.3, 20.9] | 0.7% |
| Ages 75+ | 1,940 | 21.7% | 93.4% [92.3, 94.4] | 74.9% |

Groups with lower heart disease rates get fewer cases caught *and* fewer false alarms. The model itself treats them equally well:
- **Ranking:** ROC-AUC is the same for women and men (0.831 vs. 0.830), and every race group's interval includes the overall value.
- **Calibration:** predicted risks are within about 1 percentage point of the actual rate in every group.
- **Every model:** all four models show the same 13–17 point gap in cases caught between women and men.

The gap comes from one cutoff meeting different base rates. With different base rates, a calibrated model cannot also have equal error rates at one cutoff unless its predictions are perfect (Kleinberg et al., 2016; Chouldechova, 2017). Group-specific cutoffs could equalize sensitivity, but that is a policy decision, not a modeling fix.

One more pattern: within a single age band, ranking is weaker (ROC-AUC 0.72–0.82), because age is the strongest predictor and is nearly constant inside a band.

![Heart disease rate, sensitivity and false positive rate by sex, race and age group](figures/fairness_error_rates.png)

More: [calibration by group and women vs. men for every model](figures/fairness_calibration_models.png).

## What the models learned

**Logistic regression odds ratios** (each holding the other features fixed):

| Factor | Odds ratio [95% CI] |
|---|---|
| Ever had a stroke | 3.26 [3.07, 3.47] |
| Male vs. female | 2.09 [2.02, 2.17] |
| Kidney disease | 1.84 [1.73, 1.95] |
| 10 years older | 1.78 [1.76, 1.81] |
| Diabetes | 1.66 [1.59, 1.73] |
| General health one level worse | 1.64 [1.61, 1.68] |
| Smoker | 1.43 [1.38, 1.48] |

Physical activity is a useful lesson in confounding. Active people have far lower heart disease rates in the raw data, but once age and health are held fixed, the odds ratio is 1.04 [1.00, 1.08].

**XGBoost (SHAP).** Age and general health dominate. XGBoost also learned curved effects a single logistic slope cannot show: the push toward heart disease is lowest at 7 hours of sleep and rises on either side.

![Mean absolute SHAP value per feature, and each person's SHAP values colored by feature value](figures/interpretability_shap_summary.png)

More: [odds ratios for every feature](figures/interpretability_odds_ratios.png) · [SHAP dependence for age, general health, sleep and BMI](figures/interpretability_shap_dependence.png).

All of these are associations in survey data, not causes.

## Limitations

- **It detects, it does not forecast.** Features and outcome come from the same survey, so some features (difficulty walking, poor general health, past stroke) may be consequences of heart disease. The model identifies people who report heart disease now; it does not predict future risk.
- **Self-reported data from one survey year.** Answers are unverified, and there is no external validation on another year or population.
- **Not population-representative.** The Kaggle extract has no BRFSS survey weights, so rates describe respondents, not the US population.
- **Small groups.** Some race groups have few cases (61 Asian respondents with heart disease), so their intervals are wide.
- **Duplicate removal is a judgment call.** Some of the 18,078 identical rows may be different people with the same answers. Removing them keeps copies from appearing in both training and test data.

## How the project evolved

The project started as a single notebook, kept as [`notebooks/final.ipynb`](notebooks/final.ipynb). The current pipeline fixes its main problems:
- **Balanced test set.** The notebook downsamples to a 50/50 mix before splitting, so its test set has no realistic rate and its precision is inflated.
- **Strong predictors dropped.** It removes stroke, sex and kidney disease, which are among the strongest predictors.
- **Duplicates kept.** Copies of the same row can appear in both training and test data.
- **Weak evaluation.** It reports accuracy on one fixed split with default settings.

## How to run

Tested with Python 3.13.

```bash
pip install -r requirements.txt
```

Download `heart_2020_cleaned.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease) into `data/raw/`. Then:

```bash
python -m src.train       # tune, refit and save 4 models (about 45 minutes)
python -m src.evaluate    # score the test set with bootstrap intervals (about 3 minutes)
python -m src.visualize   # make every figure in figures/
python -m pytest          # 45 tests; no dataset needed
```

Add `--quick` to `train`, `evaluate` and `visualize` for a fast check: a 20,000-row sample and fewer settings, saved under `results/quick/`.

All settings (seed, split, tuning, cutoff target, bootstrap count, figures) are in [`config.yaml`](config.yaml). Every random step uses seed 42. Re-running the evaluation and the figures gives identical numbers and byte-identical images.

## Project structure

```
config.yaml              settings for every step
data/raw/                the dataset goes here (not in git)
src/
  data/                  load, clean, split, preprocessing pipeline
  models/                one file per model: pipeline and search space
  train.py               tune, refit, save models and out-of-fold predictions
  evaluation/            metrics, cutoffs, calibration, bootstrap, fairness
  evaluate.py            score the test set once, with confidence intervals
  visualization/         one module per group of figures, plus a shared style
  visualize.py           make every figure
tests/                   unit and smoke tests (no dataset needed)
figures/                 the figures in this README
results/                 models, predictions and evaluation tables (not in git)
notebooks/final.ipynb    the original prototype
```
