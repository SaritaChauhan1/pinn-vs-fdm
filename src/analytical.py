"""Exact analytical solutions for the 1D and 2D Heat Equations."""

import numpy as np


def exact_1d_heat(x: np.ndarray, t: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Compute exact 1D heat equation solution.

    PDE: u_t = alpha * u_xx on x in [0, 1], t in [0, 1]
    IC:  u(x, 0) = sin(pi * x)
    BC:  u(0, t) = u(1, t) = 0

    Args:
        x: Spatial coordinates (broadcastable with t).
        t: Time coordinates (broadcastable with x).
        alpha: Thermal diffusivity (> 0).

    Returns:
        Exact temperature field u(x, t).
    """
    return np.exp(-alpha * (np.pi ** 2) * t) * np.sin(np.pi * x)


def exact_2d_heat(
    x: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    alpha: float = 0.05,
) -> np.ndarray:
    """Compute exact 2D heat equation solution.

    PDE: u_t = alpha * (u_xx + u_yy) on (x, y) in [0, 1]^2, t in [0, 1]
    IC:  u(x, y, 0) = sin(pi * x) * sin(pi * y)
    BC:  u = 0 on all four domain edges.

    Args:
        x: X coordinates (broadcastable with y and t).
        y: Y coordinates (broadcastable with x and t).
        t: Time coordinates (broadcastable with x and y).
        alpha: Thermal diffusivity (> 0).

    Returns:
        Exact temperature field u(x, y, t).
    """
    return (
        np.exp(-2.0 * alpha * (np.pi ** 2) * t)
        * np.sin(np.pi * x)
        * np.sin(np.pi * y)
    )


def relative_l2_error(u_pred: np.ndarray, u_exact: np.ndarray) -> float:
    """Compute relative L2 error: ||u_pred - u_exact||_2 / ||u_exact||_2."""
    u_pred_arr = np.asarray(u_pred, dtype=np.float64)
    u_exact_arr = np.asarray(u_exact, dtype=np.float64)
    denom = np.linalg.norm(u_exact_arr.ravel())
    if denom == 0.0:
        return float(np.linalg.norm((u_pred_arr - u_exact_arr).ravel()))
    return float(np.linalg.norm((u_pred_arr - u_exact_arr).ravel()) / denom)