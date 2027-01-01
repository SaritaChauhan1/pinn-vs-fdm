# pinn-vs-fdm

1D/2D Physics-Informed Neural Network (PINN) vs. Finite-Difference Method (FDM) benchmark on the Heat Equation, including inverse diffusivity discovery and an interactive Streamlit dashboard.

## Hardware & Environment

- **Local Benchmark Machine:** Lenovo LOQ 15IAX9 (16 GB RAM, 512 GB SSD, Windows 11, PowerShell)
- **GPU:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`torch 2.14.1+cu126`, Python 3.13)

## Mathematical Formulation

- **1D Heat Equation:** $u_t = \alpha u_{xx}$ on $x \in [0, 1], t \in [0, 1]$, $\alpha = 0.1$, IC $u(x,0) = \sin(\pi x)$, BC $u(0,t)=u(1,t)=0$.
- **2D Heat Equation:** $u_t = \alpha (u_{xx} + u_{yy})$ on $[0,1]^2 \times [0,1]$, $\alpha = 0.05$, Dirichlet zero BCs.
- **Metric:** Relative $L_2$ error $= \|u_{\text{pred}} - u_{\text{exact}}\|_2 / \|u_{\text{exact}}\|_2$.

## Measured Results (`results.csv`)

| Solver                      | Time (ms) | Peak RAM (MB) | Peak VRAM (MB) | Rel. L2 Error |
| --------------------------- | --------: | ------------: | -------------: | ------------: |
| FDM-CN (N=20)               |    80.360 |         0.110 |          0.000 |    2.2488e-03 |
| FDM-CN (N=40)               |    68.095 |         0.171 |          0.000 |    5.3340e-04 |
| FDM-CN (N=80)               |    59.432 |         0.327 |          0.000 |    1.2975e-04 |
| FDM-CN (N=160)              |    68.780 |         0.642 |          0.000 |    3.1788e-05 |
| FDM-FTCS (N=20)             |     7.416 |         0.015 |          0.000 |    3.7808e-03 |
| FDM-FTCS (N=40)             |    24.151 |         0.108 |          0.000 |    9.0822e-04 |
| FDM-FTCS (N=80)             |    71.100 |         0.861 |          0.000 |    2.2114e-04 |
| PINN-1D (inference 100x100) |     2.802 |         0.000 |         13.302 |    9.2487e-04 |

Training runs (measured locally): 1D PINN finished in `50.60s` (`71.9 MB` VRAM, `3.53e-04` L2), 2D PINN in `70.08s` (`249.1 MB` VRAM, `3.77e-03` L2 at $t=0.5$), and Inverse PINN recovered $\alpha = 0.10081$ vs. $0.10000$ in `35.35s`.

## Honest Trade-offs

- **FDM** is sharper and faster end-to-end for forward 1D/2D heat problems on regular grids.
- **PINNs** shine for mesh-free evaluation, smooth derivatives, and inverse parameter discovery from sparse noisy observations—at much higher training cost.

## Plots

- `outputs/plots/benchmark_4panel_1d.png`
- `outputs/plots/fdm_convergence_loglog.png`
- `outputs/plots/runtime_vs_accuracy.png`
- `outputs/plots/inverse_alpha_convergence.png`
- `outputs/plots/heat_2d_comparison.gif`

## Quickstart (PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -v
python -m benchmarks.compare
streamlit run app.py
```
