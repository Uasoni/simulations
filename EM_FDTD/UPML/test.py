import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# -------------------------
# Simulation parameters
# -------------------------
N = 100             # grid resolution (NxN Ez cells)
X, Y = 1.0, 1.0     # domain size (m)
dx, dy = X / N, Y / N
dt = 0.005          # time step
T = 5.0             # total physical time (s)
c0 = 1.0            # wave speed scaling (set to 1 for convenience)
rec_interval = 4    # frames saved per this many FDTD steps

steps = int(T / dt)

# -------------------------
# Fields: base and modified
# -------------------------
# Magnetic fields shapes (staggered)
Hx_base = np.zeros((N, N - 1))
Hy_base = np.zeros((N - 1, N))
Ez_base = np.zeros((N, N))

Hx_mod = np.zeros_like(Hx_base)
Hy_mod = np.zeros_like(Hy_base)
Ez_mod = np.zeros_like(Ez_base)

# initial Ez gaussian pulse (centered)
def create_gaussian_pulse(cx, cy, r, A=1.0):
    x = np.linspace(0, X, N)
    y = np.linspace(0, Y, N)
    X_grid, Y_grid = np.meshgrid(x, y)
    return A * np.exp(-((X_grid - cx)**2 + (Y_grid - cy)**2) / (2 * r**2))

Ez0 = create_gaussian_pulse(X/2, Y/2, 0.05, 1.0)
Ez_base[:] = Ez0
Ez_mod[:] = Ez0

# -------------------------
# Material (relative) maps
# -------------------------
eps = np.ones((N, N))   # relative permittivity at E cells
mu  = np.ones((N, N))   # relative permeability at E cells

# some test inclusions (as in your original base)
def create_material(x0, x1, y0, y1, permittivity=1.0, permeability=1.0):
    global eps, mu
    i0 = int(np.floor(x0 / dx)); i1 = int(np.ceil(x1 / dx))
    j0 = int(np.floor(y0 / dy)); j1 = int(np.ceil(y1 / dy))
    i0, i1 = max(0, i0), min(N, i1)
    j0, j1 = max(0, j0), min(N, j1)
    eps[j0:j1, i0:i1] = permittivity
    mu[j0:j1, i0:i1] = permeability

MATERIALS = [
    # (0.5, 0.6, 0.0, 1.0, 5.0, 1.0),
]
for mat in MATERIALS:
    create_material(*mat)

# compute mu at H positions (averaging)
mu_x = 0.5 * (mu[:, :-1] + mu[:, 1:])      # shape (N, N-1) for Hx
mu_y = 0.5 * (mu[:-1, :] + mu[1:, :])      # shape (N-1, N) for Hy

# -------------------------
# Base solver coefficients (your original)
# -------------------------
h_coeff_x = c0 * dt / mu_x   # shape (N, N-1)
h_coeff_y = c0 * dt / mu_y   # shape (N-1, N)
e_coeff   = c0 * dt / eps    # shape (N, N)

# -------------------------
# Unsplit A/B/C/D coefficients (as previously derived)
# We choose eps0 = mu0 = 1 in these normalized units
# sigma arrays are zero here (no UPML) -> reduces to Yee update
# But implement full formula so you can turn sigma on later.
# -------------------------
eps0 = 1.0
mu0  = 1.0

# sigma arrays (electric and magnetic conductivities). For test set to zero.
sigma_xE = np.zeros((N, N)); sigma_yE = np.zeros((N, N)); sigma_zE = np.zeros((N, N))
sigma_xH = np.zeros((N, N)); sigma_yH = np.zeros((N, N)); sigma_zH = np.zeros((N, N))

# set sigma to standard UMPL profile near edges
L = 0.1  # Thickness of PML
for i in range(N):
    for j in range(N):
        if i*dx < L:
            sigma_xE[i, j] = 1/(2*dt)*((L-i*dx)/L)**3
            sigma_xH[i, j] = 1/(2*dt)*((L-i*dx)/L)**3
        elif (X - i*dx) <= L:
            sigma_xE[i, j] = 1/(2*dt)*((L-(X-i*dx))/L)**3
            sigma_xH[i, j] = 1/(2*dt)*((L-(X-i*dx))/L)**3
        if j*dy < L:
            sigma_yE[i, j] = 1/(2*dt)*((L-j*dy)/L)**3
            sigma_yH[i, j] = 1/(2*dt)*((L-j*dy)/L)**3
        elif (Y - j*dy) <= L:
            sigma_yE[i, j] = 1/(2*dt)*((L-(Y-j*dy))/L)**3
            sigma_yH[i, j] = 1/(2*dt)*((L-(Y-j*dy))/L)**3
# sigma_z can be zero in 2D TE case
# sigma_zE and sigma_zH remain zero

# For H-coeffs we need sigma at H locations. We'll sample from grid conveniently:
# For Hx at (i, j+1/2) use sigma_yH and sigma_zH at that location; approximate by averaging E-cell sigmas.
def avg_to_Hx(arr):
    # arr is shape (N,N) at E-centers -> produce (N,N-1) at Hx-centers
    return 0.5 * (arr[:, :-1] + arr[:, 1:])

def avg_to_Hy(arr):
    # produce (N-1,N)
    return 0.5 * (arr[:-1, :] + arr[1:, :])

sx_Hx = avg_to_Hx(sigma_xH)   # shape (N,N-1)
sy_Hx = avg_to_Hx(sigma_yH)
sz_Hx = avg_to_Hx(sigma_zH)

sx_Hy = avg_to_Hy(sigma_xH)   # shape (N-1,N)
sy_Hy = avg_to_Hy(sigma_yH)
sz_Hy = avg_to_Hy(sigma_zH)

# For E-coeffs, use sigma at E-cell centers directly
sx_E = sigma_xE; sy_E = sigma_yE; sz_E = sigma_zE

# Precompute A,B,C,D arrays
# E-coeffs (at E-cells)
A_E = 1.0 + (dt/(2*eps0))*(sx_E + sy_E) + (dt**2/(4*eps0**2))*(sx_E * sy_E)
B_E = 1.0 - (dt/(2*eps0))*(sx_E + sy_E) + (dt**2/(4*eps0**2))*(sx_E * sy_E)
C_E = (dt/(eps0 * eps)) * (1.0 + (dt/(2*eps0))*sz_E)   # include relative eps scaling
D_E = (dt**2/(4*eps0**2 * (eps**2))) * (sx_E*sy_E - sz_E*(sx_E+sy_E) + sz_E**2)

# H-coeffs (at H positions). Note: include relative mu in C_H denominator
# Hx arrays shaped (N, N-1)
A_Hx = 1.0 + (dt/(2*eps0))*(sy_Hx + sz_Hx) + (dt**2/(4*eps0**2))*(sy_Hx * sz_Hx)
B_Hx = 1.0 - (dt/(2*eps0))*(sy_Hx + sz_Hx) + (dt**2/(4*eps0**2))*(sy_Hx * sz_Hx)
C_Hx = (dt / (mu0 * mu_x)) * (1.0 + (dt/(2*eps0))*sx_Hx)
D_Hx = (dt**2/(4*eps0**2)) * (sy_Hx * sz_Hx - sx_Hx*(sy_Hx+sz_Hx) + sx_Hx**2)

# Hy arrays shaped (N-1, N)
A_Hy = 1.0 + (dt/(2*eps0))*(sz_Hy + sx_Hy) + (dt**2/(4*eps0**2))*(sz_Hy * sx_Hy)
B_Hy = 1.0 - (dt/(2*eps0))*(sz_Hy + sx_Hy) + (dt**2/(4*eps0**2))*(sz_Hy * sx_Hy)
C_Hy = (dt / (mu0 * mu_y)) * (1.0 + (dt/(2*eps0))*sy_Hy)
D_Hy = (dt**2/(4*eps0**2)) * (sz_Hy * sx_Hy - sy_Hy*(sz_Hy+sx_Hy) + sy_Hy**2)

# Memory (integral) arrays (they include delta t in the stored sum)
S_Hx = np.zeros_like(Hx_mod)
S_Hy = np.zeros_like(Hy_mod)
S_E  = np.zeros_like(Ez_mod)

# -------------------------
# Helper: compute interior curl for base and mod
# -------------------------
def compute_curl_for_E(Hx, Hy):
    # returns array for Ez interior indices [1:-1,1:-1] shape (N-2, N-2)
    curl = (Hy[1:, 1:-1] - Hy[:-1, 1:-1]) / dx - (Hx[1:-1, 1:] - Hx[1:-1, :-1]) / dy
    return curl

# -------------------------
# Sim loop (both solvers)
# -------------------------
def run_both(steps):
    global Hx_base, Hy_base, Ez_base, Hx_mod, Hy_mod, Ez_mod, S_Hx, S_Hy, S_E
    hist_Hx_base, hist_Hy_base, hist_Ez_base = [], [], []
    hist_Hx_mod,  hist_Hy_mod,  hist_Ez_mod  = [], [], []

    hist_Hx_base.append(Hx_base.copy()); hist_Hy_base.append(Hy_base.copy()); hist_Ez_base.append(Ez_base.copy())
    hist_Hx_mod.append(Hx_mod.copy());   hist_Hy_mod.append(Hy_mod.copy());   hist_Ez_mod.append(Ez_mod.copy())

    for step in range(steps):
        # ---- BASE: half-step H from t -> t+dt/2 using Ez at time t
        Hx_base += - h_coeff_x * (Ez_base[:, 1:] - Ez_base[:, :-1]) / dy
        Hy_base +=   h_coeff_y * (Ez_base[1:, :] - Ez_base[:-1, :]) / dx

        # ---- MODIFIED (A,B,C,D): half-step H using Ez (t) and H(t-dt/2)
        # We compute H_new = (B_H * H_old + curl_term - D_H * S_old) / A_H
        # For Hx: curl_term = - C_Hx * (E_z^{i,j+1} - E_z^{i,j})/dy  (note sign)
        curl_Hx = - (Ez_mod[:, 1:] - Ez_mod[:, :-1]) / dy   # shape (N, N-1)
        numerator_Hx = B_Hx * Hx_mod + C_Hx * curl_Hx - D_Hx * S_Hx
        Hx_new = numerator_Hx / A_Hx

        curl_Hy = + (Ez_mod[1:, :] - Ez_mod[:-1, :]) / dx   # shape (N-1, N)
        numerator_Hy = B_Hy * Hy_mod + C_Hy * curl_Hy - D_Hy * S_Hy
        Hy_new = numerator_Hy / A_Hy

        # update H fields and memory
        Hx_old = Hx_mod.copy(); Hy_old = Hy_mod.copy()
        Hx_mod[:] = Hx_new; Hy_mod[:] = Hy_new
        S_Hx += 0.5 * dt * (Hx_mod + Hx_old)
        S_Hy += 0.5 * dt * (Hy_mod + Hy_old)

        # ---- BASE: full-step E using H(t+dt/2)
        Ez_base[1:-1, 1:-1] += e_coeff[1:-1, 1:-1] * (
            (Hy_base[1:, 1:-1] - Hy_base[:-1, 1:-1]) / dx -
            (Hx_base[1:-1, 1:] - Hx_base[1:-1, :-1]) / dy
        )
        # Dirichlet BCs
        Ez_base[0, :] = Ez_base[-1, :] = Ez_base[:, 0] = Ez_base[:, -1] = 0.0

        # ---- MODIFIED: full-step E using H(t+dt/2)
        curl_E = (Hy_mod[1:, 1:-1] - Hy_mod[:-1, 1:-1]) / dx - (Hx_mod[1:-1, 1:] - Hx_mod[1:-1, :-1]) / dy
        # compute Ez_new interior using A_E, B_E, C_E, D_E. note we use only interior slices for efficiency
        # build numerator arrays for interior
        i_slice = slice(1, -1); j_slice = slice(1, -1)
        Bcup = B_E[i_slice, j_slice] * Ez_mod[i_slice, j_slice]
        Ccup = C_E[i_slice, j_slice] * curl_E
        Dcup = D_E[i_slice, j_slice] * S_E[i_slice, j_slice]
        Ez_new_interior = (Bcup + Ccup - Dcup) / A_E[i_slice, j_slice]

        # assign back and BCs
        Ez_old = Ez_mod.copy()
        Ez_mod[1:-1, 1:-1] = Ez_new_interior
        Ez_mod[0, :] = Ez_mod[-1, :] = Ez_mod[:, 0] = Ez_mod[:, -1] = 0.0

        # update E memory
        S_E += 0.5 * dt * (Ez_mod + Ez_old)

        # save frames occasionally
        if (step + 1) % rec_interval == 0:
            hist_Hx_base.append(Hx_base.copy()); hist_Hy_base.append(Hy_base.copy()); hist_Ez_base.append(Ez_base.copy())
            hist_Hx_mod.append(Hx_mod.copy());   hist_Hy_mod.append(Hy_mod.copy());   hist_Ez_mod.append(Ez_mod.copy())

    return (hist_Hx_base, hist_Hy_base, hist_Ez_base,
            hist_Hx_mod,  hist_Hy_mod,  hist_Ez_mod)

# -------------------------
# Run
# -------------------------
frames_to_run = int(0.5 * steps)  # run fewer steps for speed in demo
res = run_both(frames_to_run)
(Hx_b_hist, Hy_b_hist, Ez_b_hist, Hx_m_hist, Hy_m_hist, Ez_m_hist) = res

# compute max absolute difference across all saved frames
max_diff = 0.0
for Eb, Em in zip(Ez_b_hist, Ez_m_hist):
    max_diff = max(max_diff, np.max(np.abs(Eb - Em)))
print("Max |Ez_base - Ez_mod| across frames:", max_diff)

# -------------------------
# Visualization: animate both side by side
# -------------------------
def visualise(hist_Ez, hist_b_Ez, show_H=False, save=False):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    
    img = ax1.imshow(hist_b_Ez[0], extent=(0, X, 0, Y), vmin=-1, vmax=1, cmap='RdBu')
    ax1.set_title('Ez field (Base)')
    ax1.set_xlabel('x (m)')
    ax1.set_ylabel('y (m)')

    img2 = ax2.imshow(hist_Ez[0], extent=(0, X, 0, Y), vmin=-1, vmax=1, cmap='RdBu')
    ax2.set_title('Ez field (Modified)')
    ax2.set_xlabel('x (m)')
    ax2.set_ylabel('y (m)')

    def update(frame):
        img.set_array(hist_b_Ez[frame])
        img2.set_array(hist_Ez[frame])
        return img, img2

    ani = animation.FuncAnimation(fig, update, frames=len(hist_Ez), blit=True, interval=100)
    if save:
        ani.save('fdtd_comparison.gif', writer='imagemagick', fps=10)
    plt.show()

visualise(Ez_m_hist, Ez_b_hist, show_H=False, save=False)
