"""
2D flow past a cylinder -- an undergrad-level CFD solver
========================================================

Method: Lattice Boltzmann Method (LBM), D2Q9 lattice, single-relaxation-time
(BGK) collision operator. This is the classic "easy to code, hard to beat for
demos" approach for incompressible-ish 2D flow. Instead of solving the
Navier-Stokes equations directly, we evolve particle *distribution functions*
f_i that stream along 9 discrete velocity directions and relax toward a local
equilibrium. The fluid velocity and density are just moments of f_i.

What you will see
-----------------
Flow enters from the left at a uniform speed and hits a circular cylinder.
The behaviour depends on the Reynolds number  Re = U * D / nu :

    Re  <~ 5        : creeping flow, streamlines wrap smoothly around
    Re ~ 5 - 40     : steady symmetric recirculation bubble behind cylinder
    Re ~ 40 - 150   : VON KARMAN VORTEX STREET -- periodic alternating shedding
    Re ~ 150 - 1000 : vortex street becomes wavy / 3D in reality, here it
                      stays 2D and turns increasingly chaotic/turbulent-looking

Change the flow regime by editing  Re  below (or pass it on the command line):

    python test.py            # live animation at default Re
    python test.py 120        # live animation, vortex street
    python test.py 1000       # live animation, chaotic wake
    python test.py 120 gif    # render to wake.gif instead of showing a window

The animation shows the VORTICITY (curl of velocity): red/blue blobs are
clockwise/counter-clockwise spinning fluid, which makes the vortices obvious.

Backend: uses CuPy (GPU) automatically if installed, else NumPy (CPU).
"""

import sys
import time

# ----------------------------------------------------------------------------
# Backend: use the GPU via CuPy if available, otherwise fall back to NumPy.
# Both expose the same API, so the solver code below is identical either way.
# ----------------------------------------------------------------------------
try:
    import cupy as xp
    _GPU = True
except Exception:
    import numpy as xp
    _GPU = False

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation


def to_cpu(a):
    """Bring an array to host memory as a NumPy array (for plotting)."""
    return xp.asnumpy(a) if _GPU else np.asarray(a)


def sync():
    """Wait for all GPU work to finish so wall-clock timings are accurate.

    CuPy launches kernels asynchronously, so without this the host would
    race ahead and report nonsense timings. No-op on the CPU/NumPy backend.
    """
    if _GPU:
        xp.cuda.runtime.deviceSynchronize()


# ============================================================================
#  Simulation parameters  --  edit these to explore
# ============================================================================
Re = float(sys.argv[1]) if len(sys.argv) > 1 else 120.0  # Reynolds number

NX, NY = 520, 180        # grid size (lattice nodes) in x (flow dir) and y
U_IN = 0.10              # inflow speed in lattice units (keep << 1 for stability)
CYL_X = NX // 5          # cylinder centre x position
CYL_Y = NY // 2          # cylinder centre y position
CYL_R = NY // 9          # cylinder radius (this is D/2)

N_STEPS = 20000          # total time steps to run (then the run ends)
PLOT_EVERY = 80          # advance this many steps between rendered frames
                         # at Re~120 the shedding period is ~2200 steps, so
                         # 20000 steps shows ~9 full vortex-shedding cycles.

# --- GIF output (used when you run:  python test.py <Re> gif) ----------------
GIF_PATH = "wake.gif"    # output file name
GIF_FPS = 25             # frames per second in the saved GIF

# ----------------------------------------------------------------------------
# Derived physics: viscosity and relaxation time from the Reynolds number.
#   Re = U * D / nu   ->   nu = U * D / Re
# In LBM the kinematic viscosity sets the BGK relaxation time tau via
#   nu = c_s^2 (tau - 1/2),   with c_s^2 = 1/3 for D2Q9.
# tau must stay > 0.5 for stability; the closer to 0.5, the higher Re you can
# reach but the noisier it gets -- exactly the trade-off you would expect.
# ----------------------------------------------------------------------------
D = 2 * CYL_R
nu = U_IN * D / Re
tau = 3.0 * nu + 0.5
omega = 1.0 / tau        # relaxation frequency used in the collision step

# ============================================================================
#  D2Q9 lattice definition
# ============================================================================
#   directions (e_i) and weights (w_i), indices laid out as:
#        6   2   5
#          \ | /
#        3 - 0 - 1
#          / | \
#        7   4   8
C = xp.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
              [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=xp.int32)
W = xp.array([4/9, 1/9, 1/9, 1/9, 1/9,
              1/36, 1/36, 1/36, 1/36], dtype=xp.float64)
CX = C[:, 0]
CY = C[:, 1]
# index of the opposite direction for each i (used for bounce-back walls)
OPP = xp.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=xp.int32)
NL = 9                    # number of lattice directions


def equilibrium(rho, ux, uy):
    """D2Q9 equilibrium distribution f_i^eq for given density and velocity."""
    usqr = ux**2 + uy**2
    feq = xp.empty((NL, NY, NX), dtype=xp.float64)
    for i in range(NL):
        cu = CX[i] * ux + CY[i] * uy          # e_i . u
        feq[i] = W[i] * rho * (1 + 3*cu + 4.5*cu**2 - 1.5*usqr)
    return feq


# ============================================================================
#  Geometry: solid mask for the cylinder
# ============================================================================
y, x = xp.meshgrid(xp.arange(NY), xp.arange(NX), indexing="ij")
solid = (x - CYL_X)**2 + (y - CYL_Y)**2 <= CYL_R**2   # True inside the cylinder

# ============================================================================
#  Initial condition: uniform rightward flow everywhere
#  A tiny sinusoidal perturbation on uy breaks the perfect symmetry so the
#  vortex street can actually start shedding (otherwise a symmetric wake can
#  sit there artificially long).
# ============================================================================
rho = xp.ones((NY, NX), dtype=xp.float64)
ux = xp.full((NY, NX), U_IN, dtype=xp.float64)
uy = 1e-4 * xp.sin(2 * xp.pi * y / NY)
f = equilibrium(rho, ux, uy)


def macroscopic(f):
    """Recover density rho and velocity (ux, uy) from distributions f_i."""
    rho = xp.sum(f, axis=0)
    ux = xp.sum(CX[:, None, None] * f, axis=0) / rho
    uy = xp.sum(CY[:, None, None] * f, axis=0) / rho
    return rho, ux, uy


def step():
    """Advance the simulation by one LBM time step."""
    global f

    # --- Outflow boundary (right edge): zero-gradient, copy from one node in.
    #     Done before computing moments so the wake can leave the domain.
    f[[3, 6, 7], :, -1] = f[[3, 6, 7], :, -2]

    # --- Compute macroscopic quantities
    rho, ux, uy = macroscopic(f)

    # --- Inflow boundary (left edge): impose uniform velocity U_IN (Zou/He).
    ux[:, 0] = U_IN
    uy[:, 0] = 0.0
    # density at inlet consistent with the known incoming populations
    rho[:, 0] = (f[[0, 2, 4], :, 0].sum(axis=0)
                 + 2 * f[[3, 6, 7], :, 0].sum(axis=0)) / (1 - ux[:, 0])

    # --- Collision (BGK relaxation toward equilibrium)
    feq = equilibrium(rho, ux, uy)
    # re-set the unknown incoming distributions at the inlet to equilibrium
    f[[1, 5, 8], :, 0] = feq[[1, 5, 8], :, 0]
    fout = f - omega * (f - feq)

    # --- Bounce-back on the cylinder: reverse every population inside the solid
    for i in range(NL):
        fout[i, solid] = f[OPP[i], solid]

    # --- Streaming: shift each population along its lattice direction
    for i in range(NL):
        f[i] = xp.roll(xp.roll(fout[i], CX[i], axis=1), CY[i], axis=0)

    return ux, uy


def vorticity(ux, uy):
    """Out-of-plane vorticity  w = d(uy)/dx - d(ux)/dy  via central differences."""
    duy_dx = (xp.roll(uy, -1, axis=1) - xp.roll(uy, 1, axis=1)) * 0.5
    dux_dy = (xp.roll(ux, -1, axis=0) - xp.roll(ux, 1, axis=0)) * 0.5
    w = duy_dx - dux_dy
    w[solid] = 0.0
    return w


def run_animation(save_path=None):
    """Animate the vorticity field.

    save_path=None -> open an interactive window (blocks until closed).
    save_path set  -> render the whole run to that GIF file and exit.
    """
    print(f"Backend : {'GPU (CuPy)' if _GPU else 'CPU (NumPy)'}")
    print(f"Grid    : {NX} x {NY}")
    print(f"Re      : {Re:.1f}   (cylinder D = {D} lattice units)")
    print(f"nu      : {nu:.5f}   tau = {tau:.4f}   omega = {omega:.4f}")
    print(f"Run     : {N_STEPS} steps, one frame every {PLOT_EVERY} steps")
    if tau <= 0.51:
        print("WARNING: tau is very close to 0.5 -- simulation may be unstable.\n"
              "         Lower Re, lower U_IN, or increase the grid/cylinder size.")
    if save_path is None:
        print("\nClose the plot window to stop.\n")
    else:
        print(f"\nRendering to {save_path} ...\n")

    fig, ax = plt.subplots(figsize=(11, 4))
    w0 = to_cpu(vorticity(ux, uy))
    vmax = 0.06
    im = ax.imshow(w0, cmap="RdBu_r", origin="lower", vmin=-vmax, vmax=vmax,
                   interpolation="bilinear")
    # draw the cylinder outline
    circle = plt.Circle((CYL_X, CYL_Y), CYL_R, color="k", zorder=5)
    ax.add_patch(circle)
    ax.set_title(f"Flow past a cylinder  --  Re = {Re:.0f}  (vorticity)")
    ax.set_xlabel("x  (flow direction ->)")
    ax.set_ylabel("y")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("vorticity")

    n_frames = N_STEPS // PLOT_EVERY
    n_cells = NX * NY                     # lattice sites updated per step
    stats = {"n": 0, "t0": time.perf_counter(), "ema": None}

    def update(frame):
        # --- advance PLOT_EVERY steps, timing just the solver work ----------
        sync()
        t_start = time.perf_counter()
        for _ in range(PLOT_EVERY):
            uxn, uyn = step()
        sync()                            # make sure the GPU is actually done
        dt = time.perf_counter() - t_start
        stats["n"] += PLOT_EVERY

        # --- performance metrics --------------------------------------------
        ms_per_step = 1e3 * dt / PLOT_EVERY
        steps_per_s = PLOT_EVERY / dt if dt > 0 else float("inf")
        mlups = n_cells * steps_per_s / 1e6          # mega lattice updates / s
        # exponential moving average smooths the jitter for a steadier readout
        stats["ema"] = (mlups if stats["ema"] is None
                        else 0.9 * stats["ema"] + 0.1 * mlups)
        elapsed = time.perf_counter() - stats["t0"]

        # --- single-line live stats bar (overwrites itself with \r) ---------
        bar = (f"\rstep {stats['n']:6d}/{N_STEPS}  "
               f"frame {frame + 1:3d}/{n_frames}  |  "
               f"{ms_per_step:6.2f} ms/step  "
               f"{steps_per_s:7.1f} steps/s  "
               f"{stats['ema']:6.1f} MLUPS  |  "
               f"elapsed {elapsed:5.1f}s")
        print(bar, end="", flush=True)

        # --- visuals --------------------------------------------------------
        w = to_cpu(vorticity(uxn, uyn))
        im.set_data(w)
        ax.set_title(f"Flow past a cylinder  --  Re = {Re:.0f}  "
                     f"(vorticity)   step {stats['n']}")
        return (im,)

    # keep a reference so the animation is not garbage-collected
    global _ani
    _ani = animation.FuncAnimation(
        fig, update, frames=n_frames,
        interval=20, blit=False, repeat=False)

    plt.tight_layout()
    if save_path is None:
        plt.show()
    else:
        _ani.save(save_path, writer=animation.PillowWriter(fps=GIF_FPS))
        plt.close(fig)
        print(f"\nSaved {save_path}")

    # --- overall performance summary ---------------------------------------
    total = time.perf_counter() - stats["t0"]
    if stats["n"] > 0 and total > 0:
        avg_mlups = n_cells * stats["n"] / total / 1e6
        print(f"\nDone: {stats['n']} steps in {total:.1f}s  "
              f"(avg {stats['n'] / total:.0f} steps/s, {avg_mlups:.1f} MLUPS)")


if __name__ == "__main__":
    make_gif = len(sys.argv) > 2 and sys.argv[2].lower() == "gif"
    run_animation(save_path=GIF_PATH if make_gif else None)
