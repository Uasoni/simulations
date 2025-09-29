import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as animation

det = open("sim.in", "r")
L, N = map(float, det.readline().split())
T, dt = map(float, det.readline().split())

psi = []

inf = open("sim.out", "r")
for i in range(int(T/dt)+1):
    line = inf.readline()
    data = [float(x) for x in line.split()]
    psi.append(np.array(data).reshape(int(N), int(N)))

fig, ax = plt.subplots(figsize=(6,5))
density = psi[0];
im = ax.imshow(density, extent=[1, L+1, 1, L+1], origin='lower', cmap='viridis', 
               vmin=0, vmax=np.max(density), zorder=1)
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('Probability Density |ψ(x,y,t)|²')

time_txt = plt.text(0.05, 0.95, f't = {0:.4f}', transform=ax.transAxes,
                    fontsize=12, verticalalignment='top',
                    bbox=dict(facecolor='white', alpha=0.5), zorder=10)

def animate(i):
    t = i * dt
    psi_t = psi[i]
    im.set_data(psi_t)
    norm = matplotlib.cm.colors.Normalize(vmin=0, vmax=np.max(psi_t))
    im.set_norm(norm)
    time_txt.set_text(f't = {t:.4f}')
    return [im, time_txt]

anim = animation.FuncAnimation(fig, animate, frames=len(psi), interval=50, blit=True, repeat=True)
# anim.save('sim.gif')

plt.show()