"""Fair GPU/CPU benchmark suite comparing FDM solvers vs 1D PINN."""

import csv
import os
import time
import tracemalloc
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.analytical import exact_1d_heat, relative_l2_error
from src.fdm_solver import solve_1d_crank_nicolson, solve_1d_ftcs
from src.pinn_model import PINN


def sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_fdm_crank_nicolson(grid_sizes: List[int], alpha: float = 0.1) -> List[Dict]:
    rows = []
    for nx in grid_sizes:
        tracemalloc.start()
        t0 = time.perf_counter()
        x, t, u = solve_1d_crank_nicolson(nx=nx, nt=500, alpha=alpha, t_final=1.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        u_ex = exact_1d_heat(x, t[-1], alpha=alpha)
        err = relative_l2_error(u[-1], u_ex)
        rows.append({
            "solver": f"FDM-CN (N={nx})",
            "category": "FDM-CN",
            "grid_or_pts": nx,
            "device": "cpu",
            "time_ms": round(elapsed_ms, 3),
            "peak_ram_mb": round(peak_bytes / (1024 ** 2), 3),
            "peak_vram_mb": 0.0,
            "rel_l2_error": err,
        })
    return rows


def benchmark_fdm_ftcs(grid_sizes: List[int], alpha: float = 0.1) -> List[Dict]:
    rows = []
    for nx in grid_sizes:
        dx = 1.0 / (nx - 1)
        # Keep r <= 0.45 for guaranteed stability
        nt = int(np.ceil(alpha * 1.0 / (0.45 * dx * dx)))

        tracemalloc.start()
        t0 = time.perf_counter()
        x, t, u = solve_1d_ftcs(nx=nx, nt=nt, alpha=alpha, t_final=1.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        u_ex = exact_1d_heat(x, t[-1], alpha=alpha)
        err = relative_l2_error(u[-1], u_ex)
        rows.append({
            "solver": f"FDM-FTCS (N={nx})",
            "category": "FDM-FTCS",
            "grid_or_pts": nx,
            "device": "cpu",
            "time_ms": round(elapsed_ms, 3),
            "peak_ram_mb": round(peak_bytes / (1024 ** 2), 3),
            "peak_vram_mb": 0.0,
            "rel_l2_error": err,
        })
    return rows


def benchmark_pinn_inference(alpha: float = 0.1) -> Dict:
    ckpt_path = os.path.join("outputs", "checkpoints", "pinn_1d_heat.pt")
    if not os.path.exists(ckpt_path):
        print(f"Skipping PINN inference benchmark (missing {ckpt_path}).")
        return {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PINN(in_dim=2, out_dim=1, hidden_layers=(64, 64, 64, 64), lb=(0.0, 0.0), ub=(1.0, 1.0)).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    x = np.linspace(0.0, 1.0, 100)
    t = np.linspace(0.0, 1.0, 100)
    tt, xx = np.meshgrid(t, x)
    xt_eval = torch.tensor(np.column_stack([xx.ravel(), tt.ravel()]), dtype=torch.float32, device=device)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    # Warm-up pass
    with torch.no_grad():
        _ = model(xt_eval)

    sync_if_cuda(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        u_pred = model(xt_eval).cpu().numpy().reshape(xx.shape)
    sync_if_cuda(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    u_ex = exact_1d_heat(xx, tt, alpha=alpha)
    err = relative_l2_error(u_pred[:, -1], u_ex[:, -1])

    return {
        "solver": "PINN-1D (inference 100x100)",
        "category": "PINN",
        "grid_or_pts": 10000,
        "device": str(device),
        "time_ms": round(elapsed_ms, 3),
        "peak_ram_mb": 0.0,
        "peak_vram_mb": round(peak_vram_mb, 3),
        "rel_l2_error": err,
    }


def generate_benchmark_plots(rows: List[Dict], alpha: float = 0.1) -> None:
    out_dir = os.path.join("outputs", "plots")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Log-log FDM convergence plot
    cn_rows = [r for r in rows if r["category"] == "FDM-CN"]
    if cn_rows:
        dxs = [1.0 / (r["grid_or_pts"] - 1) for r in cn_rows]
        errs = [r["rel_l2_error"] for r in cn_rows]
        slope, _ = np.polyfit(np.log(dxs), np.log(errs), 1)

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.loglog(dxs, errs, "o-", linewidth=2, label=f"Crank-Nicolson (slope={slope:.2f})")
        ref = [errs[0] * (d / dxs[0]) ** 2 for d in dxs]
        ax.loglog(dxs, ref, "--", color="gray", label="O(dx^2) reference")
        ax.set_xlabel("Grid spacing dx")
        ax.set_ylabel("Relative L2 Error (t=1.0)")
        ax.set_title("1D FDM Grid Convergence (Log-Log)")
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fdm_convergence_loglog.png"), dpi=150)
        plt.close(fig)

    # 2. Runtime vs Accuracy Pareto plot
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for cat, color, marker in [("FDM-CN", "#1f77b4", "o"), ("FDM-FTCS", "#ff7f0e", "s"), ("PINN", "#2ca02c", "^")]:
        sub = [r for r in rows if r["category"] == cat]
        if sub:
            ax.scatter(
                [r["time_ms"] for r in sub],
                [r["rel_l2_error"] for r in sub],
                label=cat,
                color=color,
                marker=marker,
                s=70,
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Wall-clock Time (ms, log scale)")
    ax.set_ylabel("Relative L2 Error (t=1.0, log scale)")
    ax.set_title("Runtime vs Accuracy Trade-off (1D Heat Equation)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "runtime_vs_accuracy.png"), dpi=150)
    plt.close(fig)

    # 3. 4-panel heatmap (Exact / FDM / PINN / Abs Error)
    ckpt_path = os.path.join("outputs", "checkpoints", "pinn_1d_heat.pt")
    if os.path.exists(ckpt_path):
        x, t, u_fdm = solve_1d_crank_nicolson(nx=100, nt=100, alpha=alpha, t_final=1.0)
        tt, xx = np.meshgrid(t, x)
        u_ex = exact_1d_heat(xx, tt, alpha=alpha)

        model = PINN(in_dim=2, out_dim=1, hidden_layers=(64, 64, 64, 64), lb=(0.0, 0.0), ub=(1.0, 1.0))
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        model.eval()
        with torch.no_grad():
            u_pinn = model(torch.tensor(np.column_stack([xx.ravel(), tt.ravel()]), dtype=torch.float32)).numpy().reshape(xx.shape)

        abs_err = np.abs(u_pinn - u_ex)
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
        extent = [t.min(), t.max(), x.min(), x.max()]

        panels = [
            (axes[0, 0], u_ex, "Exact Solution", "inferno"),
            (axes[0, 1], u_fdm.T, "FDM Crank-Nicolson (100x100)", "inferno"),
            (axes[1, 0], u_pinn, "PINN Prediction", "inferno"),
            (axes[1, 1], abs_err, "PINN |Abs Error|", "viridis"),
        ]
        for ax, data, title, cmap in panels:
            im = ax.imshow(data, origin="lower", aspect="auto", extent=extent, cmap=cmap)
            ax.set_title(title)
            ax.set_xlabel("t")
            ax.set_ylabel("x")
            fig.colorbar(im, ax=ax)

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "benchmark_4panel_1d.png"), dpi=150)
        plt.close(fig)


def main() -> None:
    rows: List[Dict] = []
    rows.extend(benchmark_fdm_crank_nicolson([20, 40, 80, 160]))
    rows.extend(benchmark_fdm_ftcs([20, 40, 80]))
    pinn_row = benchmark_pinn_inference()
    if pinn_row:
        rows.append(pinn_row)

    csv_path = "results.csv"
    fieldnames = ["solver", "category", "grid_or_pts", "device", "time_ms", "peak_ram_mb", "peak_vram_mb", "rel_l2_error"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} benchmark rows to {csv_path}:")
    for r in rows:
        print(
            f"  {r['solver']:28s} | {r['time_ms']:8.3f} ms | "
            f"RAM={r['peak_ram_mb']:.3f} MB | VRAM={r['peak_vram_mb']:.3f} MB | "
            f"Rel L2={r['rel_l2_error']:.4e}"
        )

    generate_benchmark_plots(rows)
    print("Saved benchmark plots to outputs/plots/")


if __name__ == "__main__":
    main()