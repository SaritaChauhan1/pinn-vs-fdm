"""Inverse PINN: discover unknown thermal diffusivity alpha from noisy 1D data."""

import argparse
import os
import random
import time
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import qmc

from src.fdm_solver import solve_1d_crank_nicolson
from src.pinn_model import PINN


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_inverse_pinn(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    # Generate noisy sparse observations from FDM solver (true alpha)
    x_grid, t_grid, u_fdm = solve_1d_crank_nicolson(
        nx=81, nt=200, alpha=args.true_alpha, t_final=1.0
    )
    rng = np.random.default_rng(args.seed)
    obs_i = rng.integers(0, len(t_grid), size=args.n_obs)
    obs_j = rng.integers(0, len(x_grid), size=args.n_obs)

    xt_obs = np.column_stack([x_grid[obs_j], t_grid[obs_i]])
    u_clean = u_fdm[obs_i, obs_j]
    noise_std = args.noise_level * max(float(np.max(np.abs(u_clean))), 1e-6)
    u_obs = u_clean + rng.normal(0.0, noise_std, size=u_clean.shape)

    xt_obs_t = torch.tensor(xt_obs, dtype=dtype, device=device)
    u_obs_t = torch.tensor(u_obs[:, None], dtype=dtype, device=device)

    sampler = qmc.LatinHypercube(d=2, seed=args.seed)
    xt_f = torch.tensor(
        sampler.random(n=args.n_colloc),
        dtype=dtype,
        device=device,
        requires_grad=True,
    )

    model = PINN(
        in_dim=2,
        out_dim=1,
        hidden_layers=(64, 64, 64, 64),
        lb=(0.0, 0.0),
        ub=(1.0, 1.0),
    ).to(device=device, dtype=dtype)

    # Positive parameterization: alpha = exp(log_alpha)
    log_alpha = torch.nn.Parameter(
        torch.tensor(np.log(args.init_alpha), dtype=dtype, device=device)
    )

    optimizer = torch.optim.Adam(
        list(model.parameters()) + [log_alpha],
        lr=args.lr,
    )

    alpha_history: List[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for step in range(1, args.epochs + 1):
        optimizer.zero_grad()

        u_f = model(xt_f)
        grads = torch.autograd.grad(
            u_f,
            xt_f,
            grad_outputs=torch.ones_like(u_f),
            create_graph=True,
            retain_graph=True,
        )[0]
        u_x = grads[:, 0:1]
        u_t = grads[:, 1:2]
        u_xx = torch.autograd.grad(
            u_x,
            xt_f,
            grad_outputs=torch.ones_like(u_x),
            create_graph=True,
            retain_graph=True,
        )[0][:, 0:1]

        alpha_est = torch.exp(log_alpha)
        loss_pde = torch.mean((u_t - alpha_est * u_xx) ** 2)
        loss_data = torch.mean((model(xt_obs_t) - u_obs_t) ** 2)
        loss = loss_pde + args.w_data * loss_data

        loss.backward()
        optimizer.step()

        alpha_history.append(float(torch.exp(log_alpha).detach().item()))
        if step == 1 or step % 500 == 0 or step == args.epochs:
            est_val = alpha_history[-1]
            rel_err = abs(est_val - args.true_alpha) / args.true_alpha * 100.0
            print(
                f"[Inverse {step:4d}/{args.epochs}] "
                f"alpha_est={est_val:.5f} (true={args.true_alpha:.5f}, err={rel_err:.2f}%) | "
                f"Loss={loss.item():.4e}"
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    final_alpha = alpha_history[-1]
    print(
        f"\nInverse PINN finished in {elapsed:.2f}s | "
        f"Recovered alpha={final_alpha:.5f} vs true={args.true_alpha:.5f}"
    )

    out_dir = os.path.join("outputs", "plots")
    os.makedirs(out_dir, exist_ok=True)
    plot_path = os.path.join(out_dir, "inverse_alpha_convergence.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(alpha_history, label="Estimated alpha", linewidth=1.8)
    ax.axhline(args.true_alpha, color="red", linestyle="--", label=f"True alpha ({args.true_alpha})")
    ax.set_xlabel("Adam Epoch")
    ax.set_ylabel("Thermal Diffusivity alpha")
    ax.set_title(f"Inverse PINN Parameter Discovery ({args.n_obs} noisy obs, {args.noise_level*100:.1f}% noise)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot: {plot_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inverse PINN for diffusivity alpha.")
    parser.add_argument("--true-alpha", type=float, default=0.1)
    parser.add_argument("--init-alpha", type=float, default=0.02)
    parser.add_argument("--n-obs", type=int, default=150)
    parser.add_argument("--noise-level", type=float, default=0.015)
    parser.add_argument("--n-colloc", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=2500)
    parser.add_argument("--w-data", type=float, default=50.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    run_inverse_pinn(parse_args())