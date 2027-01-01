"""Unit and smoke tests for analytical solutions, FDM solvers, and PINN models."""

import os

import numpy as np
import pytest
import torch

from src.analytical import exact_1d_heat, exact_2d_heat, relative_l2_error
from src.fdm_solver import (
    solve_1d_crank_nicolson,
    solve_1d_ftcs,
    solve_2d_backward_euler,
    solve_2d_ftcs,
)
from src.pinn_model import PINN


def test_analytical_1d_ic_and_bc() -> None:
    x = np.linspace(0.0, 1.0, 51)
    assert np.allclose(exact_1d_heat(x, 0.0, alpha=0.1), np.sin(np.pi * x))
    t = np.linspace(0.0, 1.0, 21)
    assert np.allclose(exact_1d_heat(0.0, t, alpha=0.1), 0.0, atol=1e-15)
    assert np.allclose(exact_1d_heat(1.0, t, alpha=0.1), 0.0, atol=1e-15)


def test_analytical_2d_ic_and_bc() -> None:
    x = np.linspace(0.0, 1.0, 21)
    y = np.linspace(0.0, 1.0, 21)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    assert np.allclose(
        exact_2d_heat(xx, yy, 0.0, alpha=0.05),
        np.sin(np.pi * xx) * np.sin(np.pi * yy),
    )
    assert np.allclose(exact_2d_heat(0.0, y, 0.5, alpha=0.05), 0.0, atol=1e-15)
    assert np.allclose(exact_2d_heat(x, 1.0, 0.5, alpha=0.05), 0.0, atol=1e-15)


def test_fdm_1d_ftcs_stability_enforced() -> None:
    with pytest.raises(ValueError, match="stability violated"):
        solve_1d_ftcs(nx=50, nt=10, alpha=0.1, t_final=1.0)


def test_fdm_2d_ftcs_stability_enforced() -> None:
    with pytest.raises(ValueError, match="stability violated"):
        solve_2d_ftcs(n=31, nt=5, alpha=0.05, t_final=1.0)


def test_fdm_1d_crank_nicolson_accuracy() -> None:
    x, t, u = solve_1d_crank_nicolson(nx=41, nt=200, alpha=0.1, t_final=1.0)
    u_ex = exact_1d_heat(x, t[-1], alpha=0.1)
    assert relative_l2_error(u[-1], u_ex) < 1e-3


def test_fdm_2d_backward_euler_shape_and_accuracy() -> None:
    x, y, t, u = solve_2d_backward_euler(n=21, nt=50, alpha=0.05, t_final=0.5)
    assert u.shape == (51, 21, 21)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    u_ex = exact_2d_heat(xx, yy, t[-1], alpha=0.05)
    assert relative_l2_error(u[-1], u_ex) < 2e-2


def test_pinn_forward_and_second_order_autograd() -> None:
    model = PINN(in_dim=2, out_dim=1, hidden_layers=(16, 16), lb=(0.0, 0.0), ub=(1.0, 1.0))
    xt = torch.rand(12, 2, requires_grad=True)
    u = model(xt)
    assert u.shape == (12, 1)

    grads = torch.autograd.grad(u, xt, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_x = grads[:, 0:1]
    u_xx = torch.autograd.grad(u_x, xt, grad_outputs=torch.ones_like(u_x), create_graph=True)[0][:, 0:1]
    assert torch.isfinite(grads).all()
    assert torch.isfinite(u_xx).all()


@pytest.mark.skipif(
    not os.path.exists(os.path.join("outputs", "checkpoints", "pinn_1d_heat.pt")),
    reason="1D PINN checkpoint not generated yet",
)
def test_pinn_1d_checkpoint_reload_cpu() -> None:
    ckpt_path = os.path.join("outputs", "checkpoints", "pinn_1d_heat.pt")
    model = PINN(in_dim=2, out_dim=1, hidden_layers=(64, 64, 64, 64), lb=(0.0, 0.0), ub=(1.0, 1.0))
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor([[0.5, 0.0]], dtype=torch.float32))
    assert out.shape == (1, 1)
    assert torch.isfinite(out).all()