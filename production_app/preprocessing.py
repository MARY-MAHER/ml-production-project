"""Reusable preprocessing steps.

The scaler is only *defined* here. It is fitted inside the Pipeline
(see training.py), so it learns from training data only.
"""

from sklearn.preprocessing import StandardScaler


def build_preprocessor() -> StandardScaler:
    return StandardScaler()
