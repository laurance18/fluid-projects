"""
2D flow past a cylinder -- an undergrad-level CFD solver
========================================================

Method: Lattice Boltzmann Method (LBM), D2Q9 lattice. Collision uses a
TWO-RELAXATION-TIME (TRT) operator with a Smagorinsky LES subgrid model, which
is dramatically more stable and accurate at high Reynolds number than the plain
single-relaxation-time (BGK) scheme this code used to ship with. Instead of
solving the Navier-Stokes equations directly, we evolve particle *distribution
functions* f_i that stream along 9 discrete velocity directions and relax
toward a local equilibrium. The fluid velocity and density are just moments of
f_i.

Why TRT + LES (vs. plain BGK)
-----------------------------
* BGK has a single relaxation time tau. As Re grows, tau -> 0.5 (the stability
  cliff) and the solution fills up with numerical noise -- the old "turbulent"
  Re=1000 wake was mostly that noise, not physics.
* TRT relaxes the symmetric (even) and antisymmetric (odd) parts of f
  separately. Fixing the "magic" combination Lambda = 3/16 pins the bounce-back
  wall exactly halfway between nodes and removes BGK's spurious, viscosity-
  dependent wall position -- so the shedding frequency / forces come out right.
* The Smagorinsky model adds a local eddy viscosity wherever the strain rate is
  large, draining energy from under-resolved scales so high-Re runs stay
  coherent instead of blowing up.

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

    python cylinder_flow.py            # live animation at default Re
    python cylinder_flow.py 120        # live animation, vortex street
    python cylinder_flow.py 1000       # live animation, chaotic wake
    python cylinder_flow.py 120 gif    # render to wake.gif instead of a window

The animation shows the VORTICITY (curl of velocity): red/blue blobs are
clockwise/counter-clockwise spinning fluid, which makes the vortices obvious.
The run also reports the Strouhal number (dimensionless shedding frequency)
measured from the lift history -- for Re~120 expect St ~ 0.16-0.18.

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

# Single precision: ~2x throughput / half the memory traffic on the GPU, which
# is the dominant cost in LBM. U_IN ~ 0.1 and rho ~ 1 sit comfortably inside
# float32's range, so accuracy is unaffected for this problem.
DTYPE = xp.float32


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

C_SMAG = 0.16            # Smagorinsky constant (eddy-viscosity strength).
                         # 0.1-0.2 is typical; larger = more numerical damping.
LAMBDA_TRT = 3.0 / 16.0  # TRT "magic" parameter: pins the bounce-back wall
                         # halfway and kills BGK's viscosity-dependent wall.

# --- GIF output (used when you run:  python cylinder_flow.py <Re> gif) -------
GIF_PATH = "wake.gif"    # output file name
GIF_FPS = 25             # frames per second in the saved GIF

# ----------------------------------------------------------------------------
# Derived physics: viscosity and relaxation time from the Reynolds number.
#   Re = U * D / nu   ->   nu = U * D / Re
# In LBM the kinematic viscosity sets the relaxation time tau via
#   nu = c_s^2 (tau - 1/2),   with c_s^2 = 1/3 for D2Q9.
# tau must stay > 0.5 for stability; with the LES model the *effective* tau is
# raised locally where it matters, so the bare tau below can sit much closer to
# 0.5 than plain BGK would tolerate.
# ----------------------------------------------------------------------------
D = 2 * CYL_R
nu = U_IN * D / Re
TAU0 = 3.0 * nu + 0.5              # bare (molecular) relaxation time
OMEGA_PLUS0 = 1.0 / TAU0           # symmetric relaxation rate (no LES)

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
              1/36, 1/36, 1/36, 1/36], dtype=DTYPE)
CX = C[:, 0]
CY = C[:, 1]
# float versions for moment sums (kept in single precision)
CXf = CX.astype(DTYPE)
CYf = CY.astype(DTYPE)
# index of the opposite direction for each i (used for bounce-back walls)
OPP = xp.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=xp.int32)
NL = 9                    # number of lattice directions

# broadcast-ready lattice vectors, shaped (NL, 1, 1)
CXb = CXf[:, None, None]
CYb = CYf[:, None, None]
Wb = W[:, None, None]


def equilibrium(rho, ux, uy):
    """D2Q9 equilibrium distribution f_i^eq, fully vectorised over directions."""
    cu = CXb * ux + CYb * uy                       # e_i . u, shape (NL,NY,NX)
    usqr = ux * ux + uy * uy
    return Wb * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usqr)


# ============================================================================
#  Geometry: solid mask for the cylinder
# ============================================================================
y, x = xp.meshgrid(xp.arange(NY), xp.arange(NX), indexing="ij")
solid = (x - CYL_X)**2 + (y - CYL_Y)**2 <= CYL_R**2   # True inside the cylinder
fluid = ~solid

# Pre-compute boundary-link masks for the momentum-exchange force calculation:
# LINK[i] is True at fluid nodes whose neighbour in direction i lies in the
# solid (i.e. links that get bounced back off the cylinder).
LINK = xp.zeros((NL, NY, NX), dtype=DTYPE)
for i in range(1, NL):
    # neighbour_solid(x) = solid(x + e_i)  ->  roll by -e_i  (np.roll[k]=a[k-shift])
    neigh_solid = xp.roll(solid, shift=(-int(CY[i]), -int(CX[i])), axis=(0, 1))
    LINK[i] = (fluid & neigh_solid).astype(DTYPE)

# ============================================================================
#  Initial condition: uniform rightward flow everywhere
#  A tiny sinusoidal perturbation on uy breaks the perfect symmetry so the
#  vortex street can actually start shedding (otherwise a symmetric wake can
#  sit there artificially long).
# ============================================================================
rho = xp.ones((NY, NX), dtype=DTYPE)
ux = xp.full((NY, NX), U_IN, dtype=DTYPE)
uy = (1e-4 * xp.sin(2 * xp.pi * y / NY)).astype(DTYPE)
f = equilibrium(rho, ux, uy)

# Force history (lattice units), filled in by step(); sized once up front so the
# inner loop never touches the host (important for GPU timing).
DRAG_HIST = xp.zeros(N_STEPS, dtype=DTYPE)
LIFT_HIST = xp.zeros(N_STEPS, dtype=DTYPE)
STEP_IDX = 0


def macroscopic(f):
    """Recover density rho and velocity (ux, uy) from distributions f_i."""
    rho = f.sum(axis=0)
    ux = (CXb * f).sum(axis=0) / rho
    uy = (CYb * f).sum(axis=0) / rho
    return rho, ux, uy


def les_omega(rho, fneq):
    """Local relaxation rates from the Smagorinsky eddy-viscosity model.

    The non-equilibrium momentum-flux tensor Pi^neq_ab = sum_i e_ia e_ib fneq_i
    gives the local strain rate without any finite differencing. Solving the
    Smagorinsky closure for the effective relaxation time yields a closed form:

        tau_eff = 0.5 ( tau0 + sqrt(tau0^2 + 18 C^2 |Pi| / rho) )

    with |Pi| = sqrt(2 Pi_ab Pi_ab). Returns the symmetric (omega_plus) and
    antisymmetric (omega_minus) rates as fields.
    """
    Pxx = (CXb * CXb * fneq).sum(axis=0)
    Pyy = (CYb * CYb * fneq).sum(axis=0)
    Pxy = (CXb * CYb * fneq).sum(axis=0)
    pi_mag = xp.sqrt(2.0 * (Pxx * Pxx + Pyy * Pyy + 2.0 * Pxy * Pxy))

    tau_eff = 0.5 * (TAU0 + xp.sqrt(TAU0 * TAU0
                                    + 18.0 * C_SMAG * C_SMAG * pi_mag / rho))
    omega_plus = 1.0 / tau_eff
    # TRT magic-parameter link between the two rates (keeps the wall fixed).
    omega_minus = 1.0 / (LAMBDA_TRT / (tau_eff - 0.5) + 0.5)
    return omega_plus, omega_minus


def step():
    """Advance the simulation by one LBM time step (TRT collision + LES)."""
    global f, STEP_IDX

    # --- Outflow boundary (right edge): zero-gradient, copy from one node in.
    #     The unknown incoming populations there point west: 3, 6, 7.
    f[[3, 6, 7], :, -1] = f[[3, 6, 7], :, -2]

    # --- Inflow boundary (left edge): proper Zou/He velocity BC.
    #     Impose ux = U_IN, uy = 0 and reconstruct the unknown east-pointing
    #     populations (1, 5, 8) from the knowns -- exact, not an equilibrium
    #     approximation.
    fc = f[:, :, 0]
    rho_in = (fc[0] + fc[2] + fc[4]
              + 2.0 * (fc[3] + fc[6] + fc[7])) / (1.0 - U_IN)
    half_dn = 0.5 * (fc[2] - fc[4])               # transverse-momentum balance
    f[1, :, 0] = fc[3] + (2.0 / 3.0) * rho_in * U_IN
    f[5, :, 0] = fc[7] - half_dn + (1.0 / 6.0) * rho_in * U_IN
    f[8, :, 0] = fc[6] + half_dn + (1.0 / 6.0) * rho_in * U_IN

    # --- Compute macroscopic quantities (now consistent with the BCs)
    rho, ux, uy = macroscopic(f)

    # --- Collision: TRT with a Smagorinsky-modulated symmetric rate ---------
    feq = equilibrium(rho, ux, uy)
    fneq = f - feq
    omega_plus, omega_minus = les_omega(rho, fneq)

    fneq_opp = fneq[OPP]                 # (f - feq) reordered to opposite dirs
    sym = 0.5 * (fneq + fneq_opp)        # symmetric (even) non-eq part
    asym = 0.5 * (fneq - fneq_opp)       # antisymmetric (odd) non-eq part
    fout = f - omega_plus[None] * sym - omega_minus[None] * asym

    # --- Force on the cylinder via momentum exchange (cheap diagnostic) -----
    #     F = sum over boundary links of e_i (fout_i + fout_{opp i}).
    #     The sum is the momentum given to the fluid; the force on the body is
    #     its negative, so drag comes out positive in the flow (+x) direction.
    exch = LINK * (fout + fout[OPP])
    if STEP_IDX < N_STEPS:
        DRAG_HIST[STEP_IDX] = -(CXb * exch).sum()
        LIFT_HIST[STEP_IDX] = -(CYb * exch).sum()
        STEP_IDX += 1

    # --- Bounce-back on the cylinder: reverse every population inside the solid
    fout[:, solid] = f[OPP][:, solid]

    # --- Streaming: shift each population along its lattice direction (one
    #     roll over both axes instead of two -- half the kernel launches).
    for i in range(NL):
        f[i] = xp.roll(fout[i], shift=(int(CY[i]), int(CX[i])), axis=(0, 1))

    return ux, uy


def vorticity(ux, uy):
    """Out-of-plane vorticity  w = d(uy)/dx - d(ux)/dy  via central differences."""
    duy_dx = (xp.roll(uy, -1, axis=1) - xp.roll(uy, 1, axis=1)) * 0.5
    dux_dy = (xp.roll(ux, -1, axis=0) - xp.roll(ux, 1, axis=0)) * 0.5
    w = duy_dx - dux_dy
    w[solid] = 0.0
    return w


def strouhal():
    """Estimate the Strouhal number St = f * D / U from the lift history.

    Uses the second half of the run (after the start-up transient) and the
    dominant non-DC frequency of the lift signal. Returns (St, freq) or
    (None, None) if there is no clear periodic signal yet.
    """
    n_done = min(STEP_IDX, N_STEPS)
    if n_done < 2000:
        return None, None
    lift = to_cpu(LIFT_HIST[:n_done])
    lift = lift[n_done // 2:]                  # drop the transient
    lift = lift - lift.mean()
    if not np.any(np.abs(lift) > 0):
        return None, None
    spec = np.abs(np.fft.rfft(lift))
    freqs = np.fft.rfftfreq(lift.size, d=1.0)  # cycles per lattice step
    spec[0] = 0.0                              # ignore the DC component
    k = int(np.argmax(spec))
    f_peak = float(freqs[k])
    if f_peak <= 0:
        return None, None
    return f_peak * D / U_IN, f_peak


def run_animation(save_path=None):
    """Animate the vorticity field.

    save_path=None -> open an interactive window (blocks until closed).
    save_path set  -> render the whole run to that GIF file and exit.
    """
    print(f"Backend : {'GPU (CuPy)' if _GPU else 'CPU (NumPy)'}  (dtype {np.dtype(DTYPE).name})")
    print(f"Grid    : {NX} x {NY}")
    print(f"Re      : {Re:.1f}   (cylinder D = {D} lattice units)")
    print(f"nu      : {nu:.5f}   tau0 = {TAU0:.4f}   omega+ = {OMEGA_PLUS0:.4f}")
    print(f"Model   : TRT (Lambda={LAMBDA_TRT:.4f}) + Smagorinsky LES (C={C_SMAG})")
    print(f"Run     : {N_STEPS} steps, one frame every {PLOT_EVERY} steps")
    if TAU0 <= 0.5:
        print("WARNING: bare tau0 <= 0.5 -- unphysical. Lower Re or U_IN, or "
              "grow the grid/cylinder.")
    elif TAU0 <= 0.51:
        print("NOTE: bare tau0 is very close to 0.5; the LES model is doing the "
              "heavy lifting for stability at this Re.")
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

    # --- accuracy check: measured shedding frequency -----------------------
    st, f_peak = strouhal()
    if st is not None:
        print(f"Strouhal: St = {st:.3f}  (shedding period ~ {1.0 / f_peak:.0f} steps)")
        if 0.12 <= st <= 0.22:
            print("          -> in the expected range for a 2D cylinder wake.")
    else:
        print("Strouhal: not enough periodic signal to measure (run longer / "
              "check Re is in the shedding range).")


if __name__ == "__main__":
    make_gif = len(sys.argv) > 2 and sys.argv[2].lower() == "gif"
    run_animation(save_path=GIF_PATH if make_gif else None)
