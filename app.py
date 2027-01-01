"""Interactive Streamlit dashboard for pinn-vs-fdm."""

import os

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

from src.analytical import exact_1d_heat, exact_2d_heat, relative_l2_error
from src.fdm_solver import solve_1d_crank_nicolson, solve_2d_backward_euler
from src.pinn_model import PINN

st.set_page_config(page_title="PINN vs FDM — Heat Equation", layout="wide")


@st.cache_resource
def load_1d_pinn(ckpt_path: str):
    if not os.path.exists(ckpt_path):
        return None
    model = PINN(
        in_dim=2,
        out_dim=1,
        hidden_layers=(64, 64, 64, 64),
        lb=(0.0, 0.0),
        ub=(1.0, 1.0),
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


@st.cache_resource
def load_2d_pinn(ckpt_path: str):
    if not os.path.exists(ckpt_path):
        return None
    model = PINN(
        in_dim=3,
        out_dim=1,
        hidden_layers=(64, 64, 64, 64, 64),
        lb=(0.0, 0.0, 0.0),
        ub=(1.0, 1.0, 1.0),
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


st.title("pinn-vs-fdm: Heat Equation Benchmark")
st.caption("CPU-safe inference comparing Finite-Difference solvers (Crank-Nicolson / Backward Euler) against Physics-Informed Neural Networks.")

with st.sidebar:
    st.header("Controls")
    alpha_1d = st.slider("1D Diffusivity (alpha)", min_value=0.02, max_value=0.25, value=0.10, step=0.01)
    nx_1d = st.slider("1D FDM Grid (N)", min_value=21, max_value=121, value=61, step=10)
    t_slice = st.slider("Time slice t", min_value=0.0, max_value=1.0, value=0.50, step=0.05)

ckpt_1d = os.path.join("outputs", "checkpoints", "pinn_1d_heat.pt")
ckpt_2d = os.path.join("outputs", "checkpoints", "pinn_2d_heat.pt")
model_1d = load_1d_pinn(ckpt_1d)
model_2d = load_2d_pinn(ckpt_2d)

tab1, tab2, tab3 = st.tabs(["1D Comparison", "2D Plate Cooling", "Inverse Discovery & Benchmark Gallery"])

with tab1:
    nt_1d = 200
    x_fdm, t_fdm, u_fdm = solve_1d_crank_nicolson(nx=nx_1d, nt=nt_1d, alpha=alpha_1d, t_final=1.0)
    t_idx = int(round(t_slice * nt_1d))
    u_ex_slice = exact_1d_heat(x_fdm, t_fdm[t_idx], alpha=alpha_1d)
    fdm_l2 = relative_l2_error(u_fdm[t_idx], u_ex_slice)

    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.plot(x_fdm, u_ex_slice, "k-", linewidth=2, label="Exact")
    ax.plot(x_fdm, u_fdm[t_idx], "--", linewidth=2, label=f"FDM Crank-Nicolson (N={nx_1d})")

    pinn_msg = "Checkpoint not found"
    if model_1d is not None:
        xt = torch.tensor(
            np.column_stack([x_fdm, np.full_like(x_fdm, t_fdm[t_idx])]),
            dtype=torch.float32,
        )
        with torch.no_grad():
            u_pinn_slice = model_1d(xt).numpy().ravel()
        ax.plot(x_fdm, u_pinn_slice, ":", linewidth=2.2, label="PINN-1D (trained at alpha=0.1)")
        pinn_l2 = relative_l2_error(u_pinn_slice, u_ex_slice)
        pinn_msg = f"{pinn_l2:.4e}"

    ax.set_xlabel("x")
    ax.set_ylabel("u(x, t)")
    ax.set_title(f"1D Heat Profile at t = {t_fdm[t_idx]:.2f}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    c1, c2 = st.columns(2)
    c1.metric("FDM Rel. L2 Error (slice)", f"{fdm_l2:.4e}")
    c2.metric("PINN-1D Rel. L2 Error (slice)", pinn_msg)

with tab2:
    alpha_2d = 0.05
    n_2d = 31
    nt_2d = 40
    x2, y2, t2, u_fdm_2d = solve_2d_backward_euler(n=n_2d, nt=nt_2d, alpha=alpha_2d, t_final=1.0)
    idx_2d = int(round(t_slice * nt_2d))
    xx2, yy2 = np.meshgrid(x2, y2, indexing="ij")
    u_ex_2d = exact_2d_heat(xx2, yy2, t2[idx_2d], alpha=alpha_2d)

    cols = st.columns(3 if model_2d is not None else 2)
    with cols[0]:
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        im = ax.imshow(u_ex_2d.T, origin="lower", extent=[0, 1, 0, 1], vmin=0, vmax=1, cmap="inferno")
        ax.set_title(f"Exact t={t2[idx_2d]:.2f}")
        plt.colorbar(im, ax=ax, fraction=0.046)
        st.pyplot(fig)
        plt.close(fig)

    with cols[1]:
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        im = ax.imshow(u_fdm_2d[idx_2d].T, origin="lower", extent=[0, 1, 0, 1], vmin=0, vmax=1, cmap="inferno")
        ax.set_title(f"FDM t={t2[idx_2d]:.2f}")
        plt.colorbar(im, ax=ax, fraction=0.046)
        st.pyplot(fig)
        plt.close(fig)

    if model_2d is not None:
        xyt = torch.tensor(
            np.column_stack([xx2.ravel(), yy2.ravel(), np.full(xx2.size, t2[idx_2d])]),
            dtype=torch.float32,
        )
        with torch.no_grad():
            u_pinn_2d = model_2d(xyt).numpy().reshape(xx2.shape)
        with cols[2]:
            fig, ax = plt.subplots(figsize=(4.2, 3.6))
            im = ax.imshow(u_pinn_2d.T, origin="lower", extent=[0, 1, 0, 1], vmin=0, vmax=1, cmap="inferno")
            ax.set_title(f"PINN-2D t={t2[idx_2d]:.2f}")
            plt.colorbar(im, ax=ax, fraction=0.046)
            st.pyplot(fig)
            plt.close(fig)

    gif_path = os.path.join("outputs", "plots", "heat_2d_comparison.gif")
    if os.path.exists(gif_path):
        st.image(gif_path, caption="2D Cooling GIF (FDM vs PINN)")

with tab3:
    if os.path.exists("results.csv"):
        st.subheader("Benchmark Table (`results.csv`)")
        st.dataframe(np.genfromtxt("results.csv", delimiter=",", names=True, dtype=None, encoding="utf-8"))

    plot_files = [
        ("4-Panel 1D Benchmark", "outputs/plots/benchmark_4panel_1d.png"),
        ("FDM Convergence (Log-Log)", "outputs/plots/fdm_convergence_loglog.png"),
        ("Runtime vs Accuracy", "outputs/plots/runtime_vs_accuracy.png"),
        ("Inverse PINN alpha Convergence", "outputs/plots/inverse_alpha_convergence.png"),
    ]
    for title, path in plot_files:
        if os.path.exists(path):
            st.image(path, caption=title, use_container_width=True)