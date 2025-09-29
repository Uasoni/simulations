import numpy as np
import scipy.integrate as spi
import scipy.sparse as sps
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as animation

INF = 1e10

# --- PARAMETERS ---
L = 10.0                # domain size: [0,1]x[0,1]
N = 200                 # grid resolution
T = 2                   # final time (adjust as needed)
dt = 0.01               # time step
def read_data():
    det = open("sim.in", "r")
    a, b = map(float, det.readline().split())
    c, d = map(float, det.readline().split())
    return a, int(b), c, d
L, N, T, dt = read_data()

# --- GRID ---
x = np.linspace(0, L, N)
y = np.linspace(0, L, N)
X, Y = np.meshgrid(x, y)

def init_psi(X, Y, x0, y0, sigma, px, py):
    norm = 1.0 / (sigma * np.sqrt(2 * np.pi))
    gauss = np.exp(- ((X - x0)**2 + (Y - y0)**2) / (4 * sigma**2))
    phase = np.exp(1j * (px * (X - x0) + py * (Y - y0)))
    return norm * gauss * phase
def well(X, Y):
    V = np.zeros_like(X)
    V[(X > 6.25) & (X < 6.5) & (Y < 4)] = 100
    V[(X > 6.25) & (X < 6.5) & (Y > 6)] = 100
    V[(X > 6.25) & (X < 6.5) & (Y > 4.5) & (Y < 5.5)] = 100
    return V

# --- INITIALISE PSI/V ---
psi0 = init_psi(X, Y, 3, 5, 1, 2*np.pi, 0).flatten()
V = well(X, Y).flatten()

# --- CREATE LAPLACIAN OPERATOR ---
def laplacian_2d(N):
    L1D = sps.diags([1, -2, 1], [-1, 0, 1], shape=(N, N), format='csr')
    L2D = (sps.kron(L1D, sps.eye(N, format='csr')) + sps.kron(sps.eye(N, format='csr'), L1D)) / (L/N)**2
    return L2D
L2D = laplacian_2d(N)

# --- TIME INTEGRATION ---
def dpsi_dt(t, psi):
    psin = -1j * (-L2D.dot(psi) + V * psi)
    return psin

sol = spi.solve_ivp(dpsi_dt, t_span=[0, T], y0=psi0, t_eval=np.arange(0, T, dt), method='RK23')
psi = sol.y.T.reshape(-1, N, N)

# --- VISUALISE ---
def create_visual():
    fig, ax = plt.subplots(figsize=(6,5))
    
    density = np.abs(psi[0])**2
    im = ax.imshow(density, extent=[0, L, 0, L], origin='lower', cmap='viridis', 
                vmin=0, vmax=np.max(density), zorder=1)
    cm_map = {
        'red': ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        'green': ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        'blue': ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        'alpha': ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
    }
    v_map = matplotlib.colors.LinearSegmentedColormap('v_map', cm_map)
    Vr = well(X, Y)
    im2 = ax.imshow(Vr, extent=[0, L, 0, L], origin='lower', cmap=v_map,
                vmin=0, vmax=np.max(Vr), zorder=2, alpha=0.75)
    
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Probability Density |ψ(x,y,t)|²')
    time_txt = plt.text(0.05, 0.95, f't = {0:.2f}', transform=ax.transAxes,
                        fontsize=12, verticalalignment='top',
                        bbox=dict(facecolor='white', alpha=0.5), zorder=10)

    def animate(i):
        density = np.abs(psi[i])**2
        im.set_data(density)
        norm = matplotlib.cm.colors.Normalize(vmin=0, vmax=np.max(density))
        im.set_norm(norm)
        time_txt.set_text(f't = {(i*dt):.2f}')
        return [im, im2, time_txt]

    anim = animation.FuncAnimation(fig, animate, frames=len(psi), interval=50, blit=True, repeat=True)
    anim.save('sim.gif', fps=10000, dpi=100)
    plt.show()

create_visual()