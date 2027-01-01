"""Train a 1D Heat Equation PINN on CUDA (or CPU fallback) with Adam + L-BFGS."""

import argparse
import os
import random
import time
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import qmc

from src.analytical import exact_1d_heat, relative_l2_error
from src.pinn_model import PINN


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_if_cuda(device: torch.device) -> None:
    """Synchronize CUDA stream for accurate wall-clock timing."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def sample_1d_points(
    n_colloc: int,
    n_ic: int,
    n_bc: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    """Generate LHS collocation points plus IC and BC training points."""
    sampler = qmc.LatinHypercube(d=2, seed=seed)
    xt_colloc = sampler.random(n=n_colloc)

    rng = np.random.default_rng(seed)
    x_ic = rng.uniform(0.0, 1.0, size=(n_ic, 1))
    t_ic = np.zeros_like(x_ic)
    u_ic = np.sin(np.pi * x_ic)

    t_bc_left = rng.uniform(0.0, 1.0, size=(n_bc // 2, 1))
    x_bc_left = np.zeros_like(t_bc_left)
    t_bc_right = rng.uniform(0.0, 1.0, size=(n_bc - n_bc // 2, 1))
    x_bc_right = np.ones_like(t_bc_right)

    xt_bc = np.vstack([np.hstack([x_bc_left, t_bc_left]), np.hstack([x_bc_right, t_bc_right])])
    u_bc = np.zeros((n_bc, 1), dtype=np.float64)

    return {
        "xt_colloc": torch.tensor(xt_colloc, dtype=dtype, device=device, requires_grad=True),
        "xt_ic": torch.tensor(np.hstack([x_ic, t_ic]), dtype=dtype, device=device),
        "u_ic": torch.tensor(u_ic, dtype=dtype, device=device),
        "xt_bc": torch.tensor(xt_bc, dtype=dtype, device=device),
        "u_bc": torch.tensor(u_bc, dtype=dtype, device=device),
    }


def compute_1d_losses(
    model: nn.Module,
    data: Dict[str, torch.Tensor],
    alpha: float,
    w_ic: float,
    w_bc: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute PDE residual, IC, BC, and weighted total MSE losses."""
    xt_f = data["xt_colloc"]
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

    pde_residual = u_t - alpha * u_xx
    loss_pde = torch.mean(pde_residual ** 2)

    loss_ic = torch.mean((model(data["xt_ic"]) - data["u_ic"]) ** 2)
    loss_bc = torch.mean((model(data["xt_bc"]) - data["u_bc"]) ** 2)
    loss_total = loss_pde + w_ic * loss_ic + w_bc * loss_bc
    return loss_total, loss_pde, loss_ic, loss_bc


def save_1d_plots(
    history: Dict[str, List[float]],
    x_grid: np.ndarray,
    t_grid: np.ndarray,
    u_exact: np.ndarray,
    u_pred: np.ndarray,
    out_dir: str,
) -> None:
    """Save loss convergence curve and 1D comparison heatmap PNG."""
    os.makedirs(out_dir, exist_ok=True)

    # 1. Loss Curve
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogy(history["total"], label="Total Loss", linewidth=1.8)
    ax.semilogy(history["pde"], label="PDE Loss", alpha=0.85)
    ax.semilogy(history["ic"], label="IC Loss", alpha=0.85)
    ax.semilogy(history["bc"], label="BC Loss", alpha=0.85)
    ax.set_xlabel("Iteration (Adam -> L-BFGS)")
    ax.set_ylabel("MSE Loss (log scale)")
    ax.set_title("1D Heat PINN Training Loss Convergence")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "pinn_1d_loss.png"), dpi=150)
    plt.close(fig)

    # 2. Exact vs PINN vs Error Heatmap
    abs_err = np.abs(u_pred - u_exact)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    extent = [t_grid.min(), t_grid.max(), x_grid.min(), x_grid.max()]

    im0 = axes[0].imshow(u_exact, origin="lower", aspect="auto", extent=extent, cmap="inferno")
    axes[0].set_title("Exact u(x, t)")
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("x")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(u_pred, origin="lower", aspect="auto", extent=extent, cmap="inferno")
    axes[1].set_title("PINN Prediction")
    axes[1].set_xlabel("t")
    fig.colorbar(im1, ax=axes[1])

    im2 = axes[2].imshow(abs_err, origin="lower", aspect="auto", extent=extent, cmap="viridis")
    axes[2].set_title("Absolute Error |PINN - Exact|")
    axes[2].set_xlabel("t")
    fig.colorbar(im2, ax=axes[2])

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "pinn_1d_comparison.png"), dpi=150)
    plt.close(fig)


def train_1d_pinn(args: argparse.Namespace) -> None:
    """Run full 1D Heat PINN training pipeline."""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64 if args.dtype == "float64" else torch.float32

    print(f"Device: {device} | Dtype: {dtype} | Colloc: {args.n_colloc}")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = PINN(
        in_dim=2,
        out_dim=1,
        hidden_layers=(64, 64, 64, 64),
        lb=(0.0, 0.0),
        ub=(1.0, 1.0),
    ).to(device=device, dtype=dtype)

    data = sample_1d_points(
        n_colloc=args.n_colloc,
        n_ic=args.n_ic,
        n_bc=args.n_bc,
        seed=args.seed,
        device=device,
        dtype=dtype,
    )

    history: Dict[str, List[float]] = {"total": [], "pde": [], "ic": [], "bc": []}
    optimizer_adam = torch.optim.Adam(model.parameters(), lr=args.lr)

    sync_if_cuda(device)
    t0 = time.perf_counter()

    # Stage 1: Adam
    for epoch in range(1, args.adam_epochs + 1):
        optimizer_adam.zero_grad()
        loss_total, loss_pde, loss_ic, loss_bc = compute_1d_losses(
            model, data, args.alpha, args.w_ic, args.w_bc
        )
        loss_total.backward()
        optimizer_adam.step()

        history["total"].append(float(loss_total.item()))
        history["pde"].append(float(loss_pde.item()))
        history["ic"].append(float(loss_ic.item()))
        history["bc"].append(float(loss_bc.item()))

        if epoch == 1 or epoch % 250 == 0 or epoch == args.adam_epochs:
            print(
                f"[Adam {epoch:4d}/{args.adam_epochs}] "
                f"Total={loss_total.item():.4e} | PDE={loss_pde.item():.4e} | "
                f"IC={loss_ic.item():.4e} | BC={loss_bc.item():.4e}"
            )

    # Stage 2: L-BFGS fine-tuning
    if args.lbfgs_iters > 0:
        optimizer_lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=args.lbfgs_iters,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            optimizer_lbfgs.zero_grad()
            loss_total, loss_pde, loss_ic, loss_bc = compute_1d_losses(
                model, data, args.alpha, args.w_ic, args.w_bc
            )
            loss_total.backward()
            history["total"].append(float(loss_total.item()))
            history["pde"].append(float(loss_pde.item()))
            history["ic"].append(float(loss_ic.item()))
            history["bc"].append(float(loss_bc.item()))
            return loss_total

        optimizer_lbfgs.step(closure)
        print(
            f"[L-BFGS done] Final Total={history['total'][-1]:.4e} | "
            f"PDE={history['pde'][-1]:.4e} | IC={history['ic'][-1]:.4e} | BC={history['bc'][-1]:.4e}"
        )

    sync_if_cuda(device)
    elapsed = time.perf_counter() - t0

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    # Evaluation on dense 100x100 grid
    x_grid = np.linspace(0.0, 1.0, 100)
    t_grid = np.linspace(0.0, 1.0, 100)
    tt, xx = np.meshgrid(t_grid, x_grid)
    u_ex = exact_1d_heat(xx, tt, alpha=args.alpha)

    model.eval()
    with torch.no_grad():
        xt_eval = torch.tensor(
            np.column_stack([xx.ravel(), tt.ravel()]),
            dtype=dtype,
            device=device,
        )
        u_pred = model(xt_eval).cpu().numpy().reshape(xx.shape)

    rel_l2 = relative_l2_error(u_pred, u_ex)
    print(
        f"\n1D PINN finished in {elapsed:.2f}s | Peak VRAM: {peak_vram_mb:.1f} MB | "
        f"Relative L2 Error: {rel_l2:.6e}"
    )

    ckpt_dir = os.path.join("outputs", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "pinn_1d_heat.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}")

    plot_dir = os.path.join("outputs", "plots")
    save_1d_plots(history, x_grid, t_grid, u_ex, u_pred, plot_dir)
    print(f"Saved plots to: {plot_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 1D Heat Equation PINN.")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--n-colloc", type=int, default=5000)
    parser.add_argument("--n-ic", type=int, default=200)
    parser.add_argument("--n-bc", type=int, default=200)
    parser.add_argument("--adam-epochs", type=int, default=1500)
    parser.add_argument("--lbfgs-iters", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--w-ic", type=float, default=10.0)
    parser.add_argument("--w-bc", type=float, default=10.0)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train_1d_pinn(parse_args())