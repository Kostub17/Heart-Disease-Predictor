"""Charts for the heart disease project, saved as PNG files.

  style.py             shared colors, fonts, line widths, titles, and saving
  eda.py               data exploration (training set only)
  performance.py       ROC / precision-recall curves, model comparison, trade-offs
  calibration.py       predicted risk vs. actual rate
  fairness.py          results by sex, race, and age band
  interpretability.py  what drives predictions (odds ratios, SHAP)

Every chart reads saved results; none of them makes a modeling choice.
"""
