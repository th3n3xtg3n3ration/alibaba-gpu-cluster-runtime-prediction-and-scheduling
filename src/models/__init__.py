"""
src.models

Runtime Prediction Model Package

PyTorch architectures for GPU job runtime prediction plus the shared
regression metric helper. Tree models are trained directly in
:mod:`src.tuning`.

Public API
----------
RuntimePredictorCNN
    1D-Convolutional network for tabular feature extraction.
RuntimePredictorLSTM
    LSTM recurrent network.
RuntimePredictorCNNLSTM
    Hybrid CNN + LSTM architecture.
evaluate_regression
    Compute MAE, RMSE, R², MAPE, and MdAE for any prediction array.

These models are trained in:
    ``notebooks/04_runtime_prediction_models.ipynb``
and used for scheduling in:
    ``notebooks/05_scheduler_evaluation.ipynb``
"""

from .evaluation import evaluate_regression
from .dl_runtime_predictor import (
    RuntimePredictorCNN,
    RuntimePredictorLSTM,
    RuntimePredictorCNNLSTM,
)

__all__ = [
    "evaluate_regression",
    "RuntimePredictorCNN",
    "RuntimePredictorLSTM",
    "RuntimePredictorCNNLSTM",
]
