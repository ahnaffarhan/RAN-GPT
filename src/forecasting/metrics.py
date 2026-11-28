
"""
Evaluation metrics for traffic forecasting.
"""

import numpy as np


def evaluate_forecast(y_true, y_pred):

    y_true = np.asarray(
        y_true,
        dtype=np.float64
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.float64
    )

    if y_true.shape != y_pred.shape:

        raise ValueError(
            "Prediction and target shapes differ."
        )

    if y_true.size == 0:
        raise ValueError("Empty observations.")

    if not (
        np.isfinite(y_true).all()
        and np.isfinite(y_pred).all()
    ):

        raise ValueError(
            "Non-finite observations."
        )

    error = y_pred - y_true

    absolute_error = np.abs(error)

    mae = np.mean(
        absolute_error
    )

    rmse = np.sqrt(
        np.mean(error ** 2)
    )

    denominator = np.sum(
        np.abs(y_true)
    )

    wape = (
        100 * absolute_error.sum() / denominator
        if denominator > 0
        else float("nan")
    )

    bias = np.mean(error)

    return {

        "mae_mbps": float(mae),

        "rmse_mbps": float(rmse),

        "wape_percent": float(wape),

        "bias_mbps": float(bias)

    }
