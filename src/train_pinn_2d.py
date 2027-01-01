"""Train a 2D Heat Equation PINN and export a side-by-side FDM vs PINN GIF."""

import argparse
import os
import random
import time
from typing import Dict

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import qmc

from src.analytical import exact_2d_heat, relative_l2_error
from src.fdm_solver import solve_2d_backward_euler
from src.pinn_model import PINN


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def sample_2d_points(
    n_colloc: int,
    n_ic: int,
    n_bc: int,
    alpha: float,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    """Sample LHS interior points (x, y, t), IC points at t=0, and 4-edge BC points."""
    sampler = qmc.LatinHypercube(d=3, seed=seed)
    xyt_colloc = sampler.random(n=n_colloc)

    rng = np.random.default_rng(seed)
    x_ic = rng.uniform(0.0, 1.0, size=(n_ic, 1))
    y_ic = rng.uniform(0.0, 1.0, size=(n_ic, 1))
    t_ic = np.zeros_like(x_ic)
    u_ic = exact_2d_heat(x_ic, y_ic, t_ic, alpha=alpha)

    per_face = max(1, n_bc // 4)
    t_face = rng.uniform(0.0, 1.0, size=(per_face, 1))
    s_face = rng.uniform(0.0, 1.0, size=(per_face, 1))

    bc_coords = np.vstack([
        np.hstack([np.zeros_like(s_face), s_face, t_face]),
        np.hstack([np.ones_like(s_face), s_face, t_face]),
        np.hstack([s_face, np.zeros_like(s_face), t_face]),
        np.hstack([s_face, np.ones_like(s_face), t_face]),
    ])
    u_bc = np.zeros((bc_coords.shape[0], 1), dtype=np.float64)

    return {
        "xyt_colloc": torch.tensor(xyt_colloc, dtype=dtype, device=device, requires_grad=True),
        "xyt_ic": torch.tensor(np.hstack([x_ic, y_ic, t_ic]), dtype=dtype, device=device),
        "u_ic": torch.tensor(u_ic, dtype=dtype, device=device),
        "xyt_bc": torch.tensor(bc_coords, dtype=dtype, device=device),
        "u_bc": torch.tensor(u_bc, dtype=dtype, device=device),
    }


def compute_2d_losses(
    model: nn.Module,
    data: Dict[str, torch.Tensor],
    alpha: float,
    w_ic: float,
    w_bc: float,
):
    xyt_f = data["xyt_colloc"]
    u_f = model(xyt_f)

    grads = torch.autograd.grad(
        u_f,
        xyt_f,
        grad_outputs=torch.ones_like(u_f),
        create_graph=True,
        retain_graph=True,
    )[0]
    u_x = grads[:, 0:1]
    u_y = grads[:, 1:2]
    u_t = grads[:, 2:3]

    u_xx = torch.autograd.grad(
        u_x,
        xyt_f,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True,
        retain_graph=True,
    )[0][:, 0:1]
    u_yy = torch.autograd.grad(
        u_y,
        xyt_f,
        grad_outputs=torch.ones_like(u_y),
        create_graph=True,
        retain_graph=True,
    )[0][:, 1:2]

    loss_pde = torch.mean((u_t - alpha * (u_xx + u_yy)) ** 2)
    loss_ic = torch.mean((model(data["xyt_ic"]) - data["u_ic"]) ** 2)
    loss_bc = torch.mean((model(data["xyt_bc"]) - data["u_bc"]) ** 2)
    loss_total = loss_pde + w_ic * loss_ic + w_bc * loss_bc
    return loss_total, loss_pde, loss_ic, loss_bc


def save_2d_cooling_gif(
    model: nn.Module,
    alpha: float,
    device: torch.device,
    dtype: torch.dtype,
    out_path: str,
    n_grid: int = 41,
    n_frames: int = 21,
) -> None:
    """Create a side-by-side GIF comparing 2D FDM (Backward Euler) vs PINN."""
    x, y, t_fdm, u_fdm = solve_2d_backward_euler(n=n_grid, nt=n_frames - 1, alpha=alpha, t_final=1.0)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    xy_flat = np.column_stack([xx.ravel(), yy.ravel()])

    frames = []
    model.eval()
    for idx in range(n_frames):
        t_val = float(t_fdm[idx])
        with torch.no_grad():
            xyt = torch.tensor(
                np.column_stack([xy_flat, np.full((xy_flat.shape[0], 1), t_val)]),
                dtype=dtype,
                device=device,
            )
            u_pinn = model(xyt).cpu().numpy().reshape(n_grid, n_grid)

        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        im0 = axes[0].imshow(u_fdm[idx].T, origin="lower", extent=[0, 1, 0, 1], vmin=0, vmax=1, cmap="inferno")
        axes[0].set_title(f"FDM (Backward Euler) t={t_val:.2f}")
        axes[0].set_xlabel("x")
        axes[0].set_ylabel("y")
        fig.colorbar(im0, ax=axes[0], fraction=0.046)

        im1 = axes[1].imshow(u_pinn.T, origin="lower", extent=[0, 1, 0, 1], vmin=0, vmax=1, cmap="inferno")
        axes[1].set_title(f"PINN t={t_val:.2f}")
        axes[1].set_xlabel("x")
        fig.colorbar(im1, ax=axes[1], fraction=0.046)

        fig.tight_layout()
        frame_path = out_path + ".tmp.png"
        fig.savefig(frame_path, dpi=110)
        plt.close(fig)
        frames.append(imageio.imread(frame_path))
        if os.path.exists(frame_path):
            os.remove(frame_path)

    imageio.mimsave(out_path, frames, duration=0.25, loop=0)


def train_2d_pinn(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64 if args.dtype == "float64" else torch.float32

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = PINN(
        in_dim=3,
        out_dim=1,
        hidden_layers=(64, 64, 64, 64, 64),
        lb=(0.0, 0.0, 0.0),
        ub=(1.0, 1.0, 1.0),
    ).to(device=device, dtype=dtype)

    data = sample_2d_points(
        n_colloc=args.n_colloc,
        n_ic=args.n_ic,
        n_bc=args.n_bc,
        alpha=args.alpha,
        seed=args.seed,
        device=device,
        dtype=dtype,
    )

    opt_adam = torch.optim.Adam(model.parameters(), lr=args.lr)
    sync_if_cuda(device)
    t0 = time.perf_counter()

    for epoch in range(1, args.adam_epochs + 1):
        opt_adam.zero_grad()
        loss_total, loss_pde, loss_ic, loss_bc = compute_2d_losses(
            model, data, args.alpha, args.w_ic, args.w_bc
        )
        loss_total.backward()
        opt_adam.step()

        if epoch == 1 or epoch % 300 == 0 or epoch == args.adam_epochs:
            print(
                f"[2D Adam {epoch:4d}/{args.adam_epochs}] "
                f"Total={loss_total.item():.4e} | PDE={loss_pde.item():.4e} | "
                f"IC={loss_ic.item():.4e} | BC={loss_bc.item():.4e}"
            )

    if args.lbfgs_iters > 0:
        opt_lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=args.lbfgs_iters,
            history_size=40,
            line_search_fn="strong_wolfe",
        )

        def closure():
            opt_lbfgs.zero_grad()
            loss_total, _, _, _ = compute_2d_losses(
                model, data, args.alpha, args.w_ic, args.w_bc
            )
            loss_total.backward()
            return loss_total

        final_loss = opt_lbfgs.step(closure)
        print(f"[2D L-BFGS done] Final Total={float(final_loss.item()):.4e}")

    sync_if_cuda(device)
    elapsed = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    # Evaluate at t = 0.5 on 41x41 grid
    grid = np.linspace(0.0, 1.0, 41)
    xx, yy = np.meshgrid(grid, grid, indexing="ij")
    tt = np.full_like(xx, 0.5)
    u_ex = exact_2d_heat(xx, yy, tt, alpha=args.alpha)

    model.eval()
    with torch.no_grad():
        xyt_eval = torch.tensor(
            np.column_stack([xx.ravel(), yy.ravel(), tt.ravel()]),
            dtype=dtype,
            device=device,
        )
        u_pred = model(xyt_eval).cpu().numpy().reshape(xx.shape)

    rel_l2 = relative_l2_error(u_pred, u_ex)
    print(
        f"\n2D PINN finished in {elapsed:.2f}s | Peak VRAM: {peak_vram_mb:.1f} MB | "
        f"Rel L2 (t=0.5): {rel_l2:.6e}"
    )

    ckpt_dir = os.path.join("outputs", "checkpoints")
    plot_dir = os.path.join("outputs", "plots")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    ckpt_path = os.path.join(ckpt_dir, "pinn_2d_heat.pt")
    torch.save(model.state_dict(), ckpt_path)
    gif_path = os.path.join(plot_dir, "heat_2d_comparison.gif")
    save_2d_cooling_gif(model, args.alpha, device, dtype, gif_path)
    print(f"Saved checkpoint: {ckpt_path} and GIF: {gif_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 2D Heat Equation PINN.")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--n-colloc", type=int, default=12000)
    parser.add_argument("--n-ic", type=int, default=400)
    parser.add_argument("--n-bc", type=int, default=400)
    parser.add_argument("--adam-epochs", type=int, default=1500)
    parser.add_argument("--lbfgs-iters", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--w-ic", type=float, default=10.0)
    parser.add_argument("--w-bc", type=float, default=10.0)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train_2d_pinn(parse_args())