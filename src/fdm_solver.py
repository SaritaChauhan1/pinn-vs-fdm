"""Finite-Difference Method (FDM) solvers for 1D and 2D Heat Equations.

Includes:
- 1D Explicit FTCS (with stability assertion r <= 0.5)
- 1D Crank-Nicolson (unconditionally stable, sparse tridiagonal)
- 2D Explicit FTCS (with stability assertion r <= 0.25 for dx = dy)
- 2D Backward Euler (unconditionally stable, sparse Kronecker Laplacian)
"""

from typing import Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.analytical import exact_1d_heat, exact_2d_heat, relative_l2_error


def solve_1d_ftcs(
    nx: int = 50,
    nt: int = 1000,
    alpha: float = 0.1,
    t_final: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve 1D heat equation using Explicit FTCS.

    Args:
        nx: Number of spatial grid points (including boundaries).
        nt: Number of time steps.
        alpha: Thermal diffusivity.
        t_final: Final simulation time.

    Returns:
        Tuple of (x, t, u) where u has shape (nt + 1, nx).
    """
    if nx < 3:
        raise ValueError("nx must be at least 3.")
    if nt < 1:
        raise ValueError("nt must be at least 1.")

    x = np.linspace(0.0, 1.0, nx)
    t = np.linspace(0.0, t_final, nt + 1)
    dx = x[1] - x[0]
    dt = t[1] - t[0]

    r = alpha * dt / (dx ** 2)
    if r > 0.5:
        raise ValueError(
            f"1D FTCS stability violated: r = alpha * dt / dx^2 = {r:.4f} > 0.5. "
            f"Increase nt or decrease nx."
        )

    u = np.zeros((nt + 1, nx), dtype=np.float64)
    u[0, :] = np.sin(np.pi * x)
    u[0, 0] = 0.0
    u[0, -1] = 0.0

    for n in range(nt):
        u[n + 1, 1:-1] = u[n, 1:-1] + r * (
            u[n, 2:] - 2.0 * u[n, 1:-1] + u[n, :-2]
        )
        u[n + 1, 0] = 0.0
        u[n + 1, -1] = 0.0

    return x, t, u


def solve_1d_crank_nicolson(
    nx: int = 50,
    nt: int = 200,
    alpha: float = 0.1,
    t_final: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve 1D heat equation using Crank-Nicolson (unconditionally stable).

    Args:
        nx: Number of spatial grid points (including boundaries).
        nt: Number of time steps.
        alpha: Thermal diffusivity.
        t_final: Final simulation time.

    Returns:
        Tuple of (x, t, u) where u has shape (nt + 1, nx).
    """
    if nx < 3:
        raise ValueError("nx must be at least 3.")
    if nt < 1:
        raise ValueError("nt must be at least 1.")

    x = np.linspace(0.0, 1.0, nx)
    t = np.linspace(0.0, t_final, nt + 1)
    dx = x[1] - x[0]
    dt = t[1] - t[0]

    r = alpha * dt / (dx ** 2)
    n_int = nx - 2

    # Build sparse matrices A * u^{n+1} = B * u^n for interior points
    main_a = (1.0 + r) * np.ones(n_int)
    off_a = (-0.5 * r) * np.ones(n_int - 1)
    a_mat = sp.diags([off_a, main_a, off_a], offsets=[-1, 0, 1], format="csc")

    main_b = (1.0 - r) * np.ones(n_int)
    off_b = (0.5 * r) * np.ones(n_int - 1)
    b_mat = sp.diags([off_b, main_b, off_b], offsets=[-1, 0, 1], format="csc")

    solve_a = spla.factorized(a_mat)

    u = np.zeros((nt + 1, nx), dtype=np.float64)
    u[0, :] = np.sin(np.pi * x)
    u[0, 0] = 0.0
    u[0, -1] = 0.0

    for n in range(nt):
        rhs = b_mat @ u[n, 1:-1]
        u[n + 1, 1:-1] = solve_a(rhs)
        u[n + 1, 0] = 0.0
        u[n + 1, -1] = 0.0

    return x, t, u


def solve_2d_ftcs(
    n: int = 31,
    nt: int = 500,
    alpha: float = 0.05,
    t_final: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve 2D heat equation on [0, 1]^2 using Explicit FTCS (dx = dy).

    Args:
        n: Number of grid points along both x and y (including boundaries).
        nt: Number of time steps.
        alpha: Thermal diffusivity.
        t_final: Final simulation time.

    Returns:
        Tuple of (x, y, t, u) where u has shape (nt + 1, n, n).
    """
    if n < 3:
        raise ValueError("n must be at least 3.")
    if nt < 1:
        raise ValueError("nt must be at least 1.")

    x = np.linspace(0.0, 1.0, n)
    y = np.linspace(0.0, 1.0, n)
    t = np.linspace(0.0, t_final, nt + 1)
    dx = x[1] - x[0]
    dt = t[1] - t[0]

    r = alpha * dt / (dx ** 2)
    if r > 0.25:
        raise ValueError(
            f"2D FTCS stability violated: r = alpha * dt / dx^2 = {r:.4f} > 0.25. "
            f"Increase nt or decrease n."
        )

    xx, yy = np.meshgrid(x, y, indexing="ij")
    u = np.zeros((nt + 1, n, n), dtype=np.float64)
    u[0] = np.sin(np.pi * xx) * np.sin(np.pi * yy)
    u[0, 0, :] = 0.0
    u[0, -1, :] = 0.0
    u[0, :, 0] = 0.0
    u[0, :, -1] = 0.0

    for step in range(nt):
        curr = u[step]
        u[step + 1, 1:-1, 1:-1] = curr[1:-1, 1:-1] + r * (
            curr[2:, 1:-1]
            + curr[:-2, 1:-1]
            + curr[1:-1, 2:]
            + curr[1:-1, :-2]
            - 4.0 * curr[1:-1, 1:-1]
        )

    return x, y, t, u


def solve_2d_backward_euler(
    n: int = 31,
    nt: int = 100,
    alpha: float = 0.05,
    t_final: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve 2D heat equation using sparse Backward Euler (unconditionally stable).

    Args:
        n: Number of grid points along both x and y (including boundaries).
        nt: Number of time steps.
        alpha: Thermal diffusivity.
        t_final: Final simulation time.

    Returns:
        Tuple of (x, y, t, u) where u has shape (nt + 1, n, n).
    """
    if n < 3:
        raise ValueError("n must be at least 3.")
    if nt < 1:
        raise ValueError("nt must be at least 1.")

    x = np.linspace(0.0, 1.0, n)
    y = np.linspace(0.0, 1.0, n)
    t = np.linspace(0.0, t_final, nt + 1)
    dx = x[1] - x[0]
    dt = t[1] - t[0]

    r = alpha * dt / (dx ** 2)
    m = n - 2

    # 1D second-difference matrix (m x m)
    e = np.ones(m)
    lap_1d = sp.diags([e, -2.0 * e, e], offsets=[-1, 0, 1], shape=(m, m), format="csc")
    eye_1d = sp.eye(m, format="csc")

    # 2D Laplacian via Kronecker sum: L_2d = I x L_1d + L_1d x I
    lap_2d = sp.kron(eye_1d, lap_1d, format="csc") + sp.kron(lap_1d, eye_1d, format="csc")
    a_mat = sp.eye(m * m, format="csc") - r * lap_2d
    solve_a = spla.factorized(a_mat)

    xx, yy = np.meshgrid(x, y, indexing="ij")
    u = np.zeros((nt + 1, n, n), dtype=np.float64)
    u[0] = np.sin(np.pi * xx) * np.sin(np.pi * yy)
    u[0, 0, :] = 0.0
    u[0, -1, :] = 0.0
    u[0, :, 0] = 0.0
    u[0, :, -1] = 0.0

    for step in range(nt):
        rhs = u[step, 1:-1, 1:-1].ravel()
        u_next_int = solve_a(rhs).reshape(m, m)
        u[step + 1, 1:-1, 1:-1] = u_next_int

    return x, y, t, u


def run_grid_convergence_1d() -> None:
    """Verify 2nd-order spatial convergence for 1D Crank-Nicolson."""
    grid_sizes = [20, 40, 80, 160]
    dxs = []
    errors = []

    print("=== 1D Crank-Nicolson Grid Convergence (alpha=0.1, t_final=1.0) ===")
    for nx in grid_sizes:
        # Use small fixed nt=2000 so temporal error doesn't mask spatial O(dx^2) slope
        x, t, u_num = solve_1d_crank_nicolson(nx=nx, nt=2000, alpha=0.1, t_final=1.0)
        u_ex = exact_1d_heat(x, t[-1], alpha=0.1)
        err = relative_l2_error(u_num[-1], u_ex)
        dx = x[1] - x[0]
        dxs.append(dx)
        errors.append(err)
        print(f"N={nx:3d} | dx={dx:.5f} | Rel L2 Error (t=1.0) = {err:.6e}")

    slope, _ = np.polyfit(np.log(dxs), np.log(errors), 1)
    print(f"Log-log convergence slope: {slope:.3f} (expected ~ 2.0 vs dx, i.e. -2.0 vs N)")


if __name__ == "__main__":
    run_grid_convergence_1d()