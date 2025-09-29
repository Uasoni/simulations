import numpy as np
import scipy.integrate as spi
import matplotlib.pyplot as plt
from matplotlib import animation

# --- PARAMETERS ---
L = 1.0                 # domain size: [0,1]x[0,1]
Nx = Ny = 200           # grid resolution
x = np.linspace(0, L, Nx)
y = np.linspace(0, L, Ny)
X, Y = np.meshgrid(x, y)

# Gaussian wave packet parameters
x0, y0 = 0.5, 0.5       # center of the packet
sigma = 0.1             # width of the packet
kx, ky = 30.0, 0.0      # wave numbers

# Time parameters
t0 = 0.0
t_final = 0.05        # final time (adjust as needed)
dt = 0.00001           # time step
times = np.arange(t0, t_final, dt)

# Maximum quantum numbers for the eigenfunction expansion
N_max = 15

# --- DEFINE EIGENFUNCTIONS AND EIGENVALUES ---
def phi(n, m, X, Y):
    """Eigenfunction for the infinite square well."""
    return 2 * np.sin(n * np.pi * X) * np.sin(m * np.pi * Y)

def energy(n, m):
    """Energy eigenvalue with ℏ=1 and 2m=1."""
    return (np.pi**2) * (n**2 + m**2)

# --- INITIAL WAVEFUNCTION (Gaussian Wave Packet) ---
def psi0_func(X, Y):
    """Initial Gaussian wave packet."""
    norm = 1.0 / (sigma * np.sqrt(2 * np.pi))
    gauss = np.exp(- ((X - x0)**2 + (Y - y0)**2) / (4 * sigma**2))
    phase = np.exp(1j * (kx * X + ky * Y))
    return norm * gauss * phase

psi0 = psi0_func(X, Y)

# --- COMPUTE EXPANSION COEFFICIENTS ---
# We use a simple trapezoidal integration on the grid.
dx = x[1]-x[0]
dy = y[1]-y[0]
coeffs = np.zeros((N_max, N_max), dtype=complex)

for n in range(1, N_max+1):
    for m in range(1, N_max+1):
        eigenfunc = phi(n, m, X, Y)
        integrand = psi0 * eigenfunc  # note: complex integrand
        coeff = spi.simpson(spi.simpson(integrand, y, dx=dy), x, dx=dx)
        coeffs[n-1, m-1] = coeff

# --- FUNCTION TO RECONSTRUCT PSI AT TIME t ---
def psi_t(t):
    psi = np.zeros_like(X, dtype=complex)
    for n in range(1, N_max+1):
        for m in range(1, N_max+1):
            c_nm = coeffs[n-1, m-1]
            phi_nm = phi(n, m, X, Y)
            psi += c_nm * phi_nm * np.exp(-1j * energy(n, m) * t)
    return psi

# --- SET UP FIGURE FOR ANIMATION ---
fig, ax = plt.subplots(figsize=(6,5))
# We display the probability density |psi|^2
density = np.abs(psi_t(0))**2
im = ax.imshow(density, extent=[0, L, 0, L], origin='lower', cmap='viridis', 
               vmin=0, vmax=np.max(density))
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('Probability Density |ψ(x,y,t)|²')

# Cache psi values for the animation
psi_cache = [psi_t(t) for t in times[::2]]

# --- ANIMATION FUNCTION ---
def animate(i):
    t = times[2*i]
    psi = psi_t(t)
    density = np.abs(psi)**2
    im.set_data(density)
    # ax.set_title(f'Probability Density |ψ(x,y,t)|² at t = {t:.6f}')
    return [im]

anim = animation.FuncAnimation(fig, animate, frames=len(times[::2]), interval=5, blit=True, repeat=False)
# --- SAVE ANIMATION ---
anim.save('output.gif')

# --- SHOW ANIMATION ---
plt.show()