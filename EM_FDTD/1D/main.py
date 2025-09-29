import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as spi
import matplotlib.animation as animation

N = 500  # Number of grid points
X = 5  # Length of domain
dx = X / N  # Spatial step
dt = 0.01  # Time step
T = 10.0  # Total time
c0 = 1.0  # Speed of light

H = np.zeros(N)  # Magnetic field (y)
E = np.zeros(N)  # Electric field (z)

def create_gaussian_pulse(c, r, A=1.0):
    t = np.linspace(0, N*dx, N)
    return A * np.exp(-((t-c)**2) / (2*r**2))
E = create_gaussian_pulse(X/2, 0.1, 1.0)

eps = np.ones(N)  # Permittivity
mu = np.ones(N)  # Permeability

def create_material(start, end, permittivity=1.0, permeability=1.0):
    global eps, mu
    start_idx = int(start / dx)
    end_idx = int(end / dx)
    eps[start_idx:end_idx] = permittivity
    mu[start_idx:end_idx] = permeability
MATERIALS = [
    (3.5, 4.5, 1.0, 5.0),
]
for i in MATERIALS:
    create_material(*i)

h_coeff = c0*dt/(mu*dx)  # Update coefficients for H
e_coeff = c0*dt/(eps*dx)  # Update coefficients for E

def update(half_step):
    global H, E
    if half_step:
        for i in range(0, N-1):
            H[i] += h_coeff[i] * (E[i+1] - E[i])
    else:
        for i in range(1, N):
            E[i] += e_coeff[i] * (H[i] - H[i-1])

def run_simulation(steps):
    global H, E, MATERIALS
    hist_H = np.zeros((steps+1, N))
    hist_E = np.zeros((steps+1, N))
    hist_H[0] = H.copy()
    hist_E[0] = E.copy()
    for step in range(steps):
        update(1)
        hist_H[step+1] = H.copy()
        update(0)
        hist_E[step+1] = E.copy()

    fig, ax = plt.subplots()

    for i in MATERIALS:
        ax.axvspan(i[0], i[1], color=(abs(i[2]-1)/9, 0, abs(i[3]-1)/9, 0.5))

    line_H, = ax.plot(np.arange(N) * dx, hist_H[0], label='H(y)')
    line_E, = ax.plot(np.arange(N) * dx, hist_E[0], label='E(z)')
    ax.set_xlabel('Position (x)')
    ax.set_ylabel('Field Value')
    ax.set_title('1D FDTD Simulation')
    ax.set_xlim(0, N * dx)
    ax.set_ylim(-1, 1)
    ax.grid()
    ax.legend()

    time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes)

    def animate(i):
        line_H.set_ydata(hist_H[i])
        line_E.set_ydata(hist_E[i])
        time_text.set_text(f't={i*dt:.2f}s')
        return [line_H, line_E, time_text]
    anim = animation.FuncAnimation(fig, animate, frames=steps, interval=10, blit=True)
    
    plt.show()

run_simulation(int(T//dt))