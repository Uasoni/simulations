import numpy as np
import scipy.integrate as spi
import scipy.linalg as spla
import scipy.sparse as sps
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as animation

INF = 1e10

# --- PARAMETERS ---
L = 1.0                 # domain size: [0,1]x[0,1]
N = 200                 # grid resolution
T = 5              # final time (adjust as needed)
dt = 0.01            # time step
def read_data():
    det = open("sim.in", "r")
    a, b = map(float, det.readline().split())
    c, d = map(float, det.readline().split())
    return a, int(b), c, d

L, N, T, dt = read_data()

psi = [] # psi[i] = psi at time i*dt*save_interval, i = 0,1,2,...,int(T/dt), psi[i] is a 2D array of size (N,N)
V = np.zeros((N, N)) # V[i,j] = 0

# --- GRID ---
x = np.linspace(0, L, N)
y = np.linspace(0, L, N)
X, Y = np.meshgrid(x, y)

def init_psi(X, Y, x0, y0, sigma, kx, ky):
    norm = 1.0 / (sigma * np.sqrt(2 * np.pi))
    gauss = np.exp(- ((X - x0)**2 + (Y - y0)**2) / (4 * sigma**2))
    phase = np.exp(1j * (kx * (X - x0) + ky * (Y - y0)))
    psi.append(norm * gauss * phase)

# --- INITIALISE PSI/V ---
init_psi(X, Y, 5, 5, 1, 5, 0)
V = np.zeros((N, N))

# --- CREATE LAPLACIAN OPERATOR ---
def laplacian_2d(N):
    e = np.ones(N*N)
    L2D = sps.diags([-4*e, e[:-1], e[1:]], [0, -1, 1], shape=(N*N, N*N), format='csr')
    return L2D
L2D = laplacian_2d(N)

# --- TIME INTEGRATION ---
def time_evolution(psi, V, dt):
    H = -1 * L2D + sps.diags(V.flatten(), 0, format='csr')
    psi_new = psi.flatten() - 1j * dt * H @ psi.flatten()
    return psi_new.reshape(N, N)

# --- TIME STEPPING ---
curr_psi = psi[0]
save_interval = 100

for i in range(int(T/dt)):
    if (i+1) % 100 == 0:
        print(f"Step {i+1}/{int(T/dt)}")
    psi_new = time_evolution(curr_psi, V, dt)
    psi_new[0, :] = psi_new[-1, :] = 0
    psi_new[:, 0] = psi_new[:, -1] = 0
    curr_psi = psi_new
    if (i+1) % save_interval == 0:
        psi.append(curr_psi)

# --- VISUALISE ---
def create_visual(fps):
    fig, ax = plt.subplots(figsize=(6,5))
    psi_anim = psi[::fps]
    
    density = np.abs(psi_anim[0])**2
    im = ax.imshow(density, extent=[1, L+1, 1, L+1], origin='lower', cmap='viridis', 
                vmin=0, vmax=np.max(density), zorder=1)
    
    # im = ax.imshow(np.angle(psi_anim[0]), extent=[1, L+1, 1, L+1], origin='lower', cmap='hsv',
    #             vmin=-np.pi, vmax=np.pi, alpha=0.5, zorder=2)

    # phase_cmap = plt.cm.hsv(np.angle(psi_anim[0]) / (2 * np.pi))[:, :, :3] * density[..., np.newaxis]
    # im = ax.imshow(phase_cmap, extent=[1, L+1, 1, L+1], origin='lower', zorder=2)

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Probability Density |ψ(x,y,t)|²')

    time_txt = plt.text(0.05, 0.95, f't = {0:.4f}', transform=ax.transAxes,
                        fontsize=12, verticalalignment='top',
                        bbox=dict(facecolor='white', alpha=0.5), zorder=10)

    def animate(i):
        t = i * dt * fps * save_interval
        density = np.abs(psi_anim[i])**2
        # phase_cmap = plt.cm.hsv(np.angle(psi_anim[i]) / (2 * np.pi))[:, :, :3] * density[..., np.newaxis]
        # im.set_array(phase_cmap)
        im.set_data(density)
        # norm = matplotlib.cm.colors.Normalize(vmin=0, vmax=np.max(density))
        # im.set_norm(norm)
        # im.set_array(np.angle(psi_anim[i]))
        time_txt.set_text(f't = {t:.4f}')
        return [im, time_txt]

    anim = animation.FuncAnimation(fig, animate, frames=len(psi_anim), interval=1, blit=True, repeat=True)
    anim.save('sim.gif', fps=10000, dpi=100)

    plt.show()

create_visual(1)