# 2D FDTD (TMz) with CPML-style PML, quiver overlay, material rectangles
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle

# ---------------------------
# Grid / sim parameters
# ---------------------------
Nx, Ny = 100, 100      # Ez cells
Lx, Ly = 1.0, 1.0
dx, dy = Lx / Nx, Ly / Ny
c0 = 1.0               # normalized
dt = 0.005              # auto CFL if None
T = 1.0
snap_interval = 2      # how many timesteps between saved frames

# ---------------------------
# Fields (Yee)
# ---------------------------
Ez = np.zeros((Nx, Ny), dtype=float)
Hx = np.zeros((Nx, Ny - 1), dtype=float)   # at (i*dx, (j+1/2)dy)
Hy = np.zeros((Nx - 1, Ny), dtype=float)   # at ((i+1/2)dx, j*dy)

# ---------------------------
# Materials at Ez centers
# ---------------------------
eps = np.ones((Nx, Ny), dtype=float)   # relative permittivity
mu  = np.ones((Nx, Ny), dtype=float)   # relative permeability

# Example inclusion(s) (x0,x1,y0,y1, eps_rel, mu_rel)
MATERIALS = [
    (0.6, 0.85, 0.2, 0.8, 4.0, 1.0),
]
for (x0, x1, y0, y1, ep, mm) in MATERIALS:
    i0 = max(0, int(np.floor(x0/dx))); i1 = min(Nx, int(np.ceil(x1/dx)))
    j0 = max(0, int(np.floor(y0/dy))); j1 = min(Ny, int(np.ceil(y1/dy)))
    eps[i0:i1, j0:j1] = ep
    mu[i0:i1, j0:j1] = mm

# averages for mu on H locations
mu_x = 0.5*(mu[:, :-1] + mu[:, 1:])    # shape (Nx, Ny-1)
mu_y = 0.5*(mu[:-1, :] + mu[1:, :])    # shape (Nx-1, Ny)

# ---------------------------
# PML parameters
# ---------------------------
pml_cells = 20          # thickness in grid cells (on each side)
# choose sigma_max based on desired attenuation (tuned empirically)
sigma_max = 3.0 / dx    # moderate; increase for stronger attenuation

# Build sigma profiles for Ez cell centers (arrays sigma_x_cell[i], sigma_y_cell[j])
sigma_x_cell = np.zeros(Nx)
sigma_y_cell = np.zeros(Ny)

# left PML
for i in range(pml_cells):
    x_norm = (pml_cells - i) / pml_cells    # 1 at boundary interior -> 0 at inside
    sigma_x_cell[i] = (sigma_max * (x_norm**2))
# right PML
for i in range(Nx - pml_cells, Nx):
    x_norm = (i - (Nx - pml_cells - 1)) / pml_cells
    sigma_x_cell[i] = (sigma_max * (x_norm**2))
# bottom & top PML
for j in range(pml_cells):
    y_norm = (pml_cells - j) / pml_cells
    sigma_y_cell[j] = (sigma_max * (y_norm**2))
for j in range(Ny - pml_cells, Ny):
    y_norm = (j - (Ny - pml_cells - 1)) / pml_cells
    sigma_y_cell[j] = (sigma_max * (y_norm**2))

# sigma arrays at H locations constructed by averaging neighboring cell sigma
# for Hx (located between Ez cells in y):
sigma_hx = 0.5*(sigma_y_cell[:-1] + sigma_y_cell[1:])   # length Ny-1 (only y dependence)
# we broadcast to shape (Nx, Ny-1)
sigma_Hx = np.tile(sigma_hx[np.newaxis, :], (Nx, 1))

# for Hy (located between Ez cells in x):
sigma_hy = 0.5*(sigma_x_cell[:-1] + sigma_x_cell[1:])   # length Nx-1
sigma_Hy = np.tile(sigma_hy[:, np.newaxis], (1, Ny))

# for Ez derivatives, we need sigma arrays matching derivative shapes:
# derivative Hy_x (shape Nx-1, Ny) uses sigma_x at Hy positions -> use sigma_Hy
# derivative Hx_y (shape Nx, Ny-1) uses sigma_y at Hx positions -> use sigma_Hx

# ---------------------------
# Time step (CFL)
# ---------------------------
if dt is None:
    max_eps_mu = np.max(eps * mu)
    dt = 0.99 * np.sqrt(max_eps_mu) / (c0 * np.sqrt((1.0/dx**2) + (1.0/dy**2)))
print("dt =", dt)
n_steps = int(np.ceil(T / dt))
print("n_steps =", n_steps)

# ---------------------------
# precompute coefficients
h_coeff_x = (c0 * dt) / mu_x      # for Hx update (shape Nx, Ny-1)
h_coeff_y = (c0 * dt) / mu_y      # for Hy update (shape Nx-1, Ny)
e_coeff   = (c0 * dt) / eps       # for Ez update (shape Nx, Ny)

# CPML recurrence coefficients (simple simplified form: b = exp(-sigma dt), a = b - 1)
# For fields associated with derivatives we need b/a arrays matched to derivative shapes:
b_Hx = np.exp(-sigma_Hx * dt)
a_Hx = b_Hx - 1.0

b_Hy = np.exp(-sigma_Hy * dt)
a_Hy = b_Hy - 1.0

# For Ez convolution terms we use same sigma arrays but may index appropriately later.

# ---------------------------
# Auxiliary (psi) arrays for convolution
# psi_Hx corresponds to the (dEz/dy) convolution at Hx locations (shape Nx, Ny-1)
psi_Hx = np.zeros_like(Hx)
# psi_Hy corresponds to the (dEz/dx) convolution at Hy locations (shape Nx-1, Ny)
psi_Hy = np.zeros_like(Hy)

# psi_E_x, psi_E_y correspond to convolutions of Hy/Hx derivatives for Ez update.
# shapes chosen to fit interior updates (we will index [1:-1,1:-1] later)
psi_Ex = np.zeros((Nx, Ny), dtype=float)   # will use psi_Ex[1:-1, :] to match hy_diff (Nx-2, Ny)
psi_Ey = np.zeros((Nx, Ny), dtype=float)   # will use psi_Ey[:, 1:-1] to match hx_diff (Nx, Ny-2)

# ---------------------------
# Initial condition - Gaussian Ez
def gaussian_2d(x0, y0, sx, sy, amp=1.0):
    xs = (np.arange(Nx) + 0.5) * dx
    ys = (np.arange(Ny) + 0.5) * dy
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    return amp * np.exp(-((X-x0)**2)/(2*sx**2) - ((Y-y0)**2)/(2*sy**2))

Ez += gaussian_2d(Lx/4, Ly/2, 0.03, 0.03, amp=1.0)
Ez[0,:] = Ez[-1,:] = Ez[:,0] = Ez[:,-1] = 0.0

# ---------------------------
# Update functions (with CPML-style psi terms)
def step_half_update_H_from_E(Ez, Hx, Hy):
    """
    Update Hx, Hy by dt/2 using Ez at time t. CPML adds psi_Hx / psi_Hy contributions.
    """
    # derivative dEz/dy at Hx locations: shape (Nx, Ny-1)
    dEz_dy = (Ez[:, 1:] - Ez[:, :-1]) / dy

    # update psi_Hx at Hx locations: psi = b * psi + a * dEz_dy
    # b_Hx and a_Hx shapes: (Nx, Ny-1)
    global psi_Hx
    psi_Hx = b_Hx * psi_Hx + a_Hx * dEz_dy

    # Hx update: note we add psi term (convolution) to derivative
    Hx += - h_coeff_x * (dEz_dy + psi_Hx)

    # derivative dEz/dx at Hy locations: shape (Nx-1, Ny)
    dEz_dx = (Ez[1:, :] - Ez[:-1, :]) / dx

    # update psi_Hy
    global psi_Hy
    psi_Hy = b_Hy * psi_Hy + a_Hy * dEz_dx

    # Hy update
    Hy +=   h_coeff_y * (dEz_dx + psi_Hy)

def step_full_update_E_from_H(Ez, Hx, Hy):
    """
    Update Ez by dt using H at t+dt/2. Includes CPML psi contributions.
    """
    global psi_Ex, psi_Ey

    # derivatives (full arrays)
    # hy_diff: (Hy[1:, :] - Hy[:-1, :]) / dx -> shape (Nx-2, Ny)
    hy_diff = (Hy[1:, :] - Hy[:-1, :]) / dx

    # hx_diff: (Hx[:, 1:] - Hx[:, :-1]) / dy -> shape (Nx, Ny-2)
    hx_diff = (Hx[:, 1:] - Hx[:, :-1]) / dy

    # Update psi arrays on interior-aligned slices (use proper slices of b/a)
    # For psi_Ex (aligned with hy_diff which is length Nx-2 along x), update psi_Ex[1:-1, :]
    # Use b_Hy[1:, :] and a_Hy[1:, :] which have shape (Nx-2, Ny)
    psi_Ex[1:-1, :] = b_Hy[1:, :] * psi_Ex[1:-1, :] + a_Hy[1:, :] * hy_diff

    # For psi_Ey (aligned with hx_diff which is length Ny-2 along y), update psi_Ey[:, 1:-1]
    # Use b_Hx[:, 1:] and a_Hx[:, 1:] which have shape (Nx, Ny-2)
    psi_Ey[:, 1:-1] = b_Hx[:, 1:] * psi_Ey[:, 1:-1] + a_Hx[:, 1:] * hx_diff

    # Now compute the curl + psi terms on Ez interior [1:-1,1:-1]
    hy_term = (Hy[1:, 1:-1] - Hy[:-1, 1:-1]) / dx      # (Nx-2, Ny-2)
    hx_term = (Hx[1:-1, 1:] - Hx[1:-1, :-1]) / dy      # (Nx-2, Ny-2)

    # interior psi contributions (same interior indexing)
    psiEx_int = psi_Ex[1:-1, 1:-1]   # (Nx-2, Ny-2)
    psiEy_int = psi_Ey[1:-1, 1:-1]   # (Nx-2, Ny-2)

    curl = hy_term - hx_term + psiEx_int + psiEy_int

    Ez[1:-1, 1:-1] += e_coeff[1:-1, 1:-1] * curl

    # enforce Dirichlet Ez boundaries
    Ez[0, :] = Ez[-1, :] = Ez[:, 0] = Ez[:, -1] = 0.0

# ---------------------------
# Helper: convert staggered H to centered H for quiver
def H_to_centered(Hx, Hy):
    Hx_c = np.zeros((Nx, Ny), dtype=float)
    Hy_c = np.zeros((Nx, Ny), dtype=float)
    # Hx: shape (Nx,Ny-1)
    if Ny > 2:
        Hx_c[:, 1:-1] = 0.5*(Hx[:, 1:] + Hx[:, :-1])
    Hx_c[:, 0] = Hx[:, 0]
    Hx_c[:, -1] = Hx[:, -1]
    # Hy: shape (Nx-1,Ny)
    if Nx > 2:
        Hy_c[1:-1, :] = 0.5*(Hy[1:, :] + Hy[:-1, :])
    Hy_c[0, :] = Hy[0, :]
    Hy_c[-1, :] = Hy[-1, :]
    return Hx_c, Hy_c

# ---------------------------
# Run and animate (save snapshots)
def run_and_animate(n_steps, snap_interval=2, quiver_scale=5.0, quiver_width=0.002, show=True):
    Ez_frames = []
    Hx_frames = []
    Hy_frames = []

    Ez_frames.append(Ez.copy())
    Hx_frames.append(Hx.copy())
    Hy_frames.append(Hy.copy())

    for step in range(n_steps):
        step_half_update_H_from_E(Ez, Hx, Hy)
        step_full_update_E_from_H(Ez, Hx, Hy)
        if step % snap_interval == 0:
            Ez_frames.append(Ez.copy())
            Hx_frames.append(Hx.copy())
            Hy_frames.append(Hy.copy())

    # Plotting + quiver
    fig, ax = plt.subplots(figsize=(6,6))

    rects = []
    for (x0, x1, y0, y1, _, _) in MATERIALS:
        rect = Rectangle((x0, y0), x1-x0, y1-y0, facecolor=(0.7,0.7,0.7,0.4), edgecolor='k', linewidth=1.0)
        rects.append(rect)
        ax.add_patch(rect)

    im = ax.imshow(Ez_frames[0].T, origin='lower', extent=(0,Lx,0,Ly),
                   cmap='RdBu', vmin=-1.0, vmax=1.0, interpolation='bilinear', zorder=1)
    # bring rectangles to front
    for rect in rects:
        rect.set_zorder(2)

    x_centers = (np.arange(Nx)+0.5)*dx
    y_centers = (np.arange(Ny)+0.5)*dy
    Xc, Yc = np.meshgrid(x_centers, y_centers)

    Hx_c0, Hy_c0 = H_to_centered(Hx_frames[0], Hy_frames[0])
    quiv = ax.quiver(Xc, Yc, Hx_c0.T, Hy_c0.T, scale=quiver_scale,
                     pivot='mid', width=quiver_width, color='k', zorder=3)

    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, color='k')

    def animate(k):
        im.set_array(Ez_frames[k].T)
        Hx_c, Hy_c = H_to_centered(Hx_frames[k], Hy_frames[k])
        quiv.set_UVC(Hx_c.T, Hy_c.T)
        time_text.set_text(f't = {k*snap_interval*dt:.4f}')
        return [im, quiv, time_text]

    ani = animation.FuncAnimation(fig, animate, frames=len(Ez_frames), interval=30, blit=True)
    if show:
        plt.show()
    return ani

# ---------------------------
# Run main
if __name__ == "__main__":
    ani = run_and_animate(n_steps, snap_interval=snap_interval, show=True,
                          quiver_scale=6.0, quiver_width=0.002)
