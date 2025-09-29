from flask import Flask, render_template, request, Response
import os
import io
import json
import numpy as np
import scipy.sparse as sps
from scipy.integrate import RK23
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

DEFAULTS = {
    'L': 10.0,
    'N': 100,
    'T': 10.0,
    'dt': 0.01,
    'x0': 3.0,
    'y0': 5.0,
    'sigma': 1.0,
    'px': 10.0,
    'py': 0.0
}
CURRENT_PARAMS = DEFAULTS.copy()

def parse_params(src):
    p = {}
    for k, dv in DEFAULTS.items():
        val = src.get(k, '')
        if val != '':
            p[k] = int(val) if k=='N' else float(val)
        else:
            p[k] = dv

    V_json = src.get('V_grid', '')
    if V_json:
        active = json.loads(V_json)
        p['V_active'] = active
    else:
        p['V_active'] = None
    return p

def well_override(default_flat, override_flat, N, default_value = 100.0):
    ret = default_flat.copy()
    if override_flat is not None:
        for i_canvas, j in override_flat:
            i = (N - 1) - i_canvas
            idx = i * N + j
            ret[idx] = default_value
    return ret

def init_psi(X, Y, x0, y0, sigma, px, py):
    norm = 1.0 / (sigma * np.sqrt(2 * np.pi))
    gauss = np.exp(-((X - x0)**2 + (Y - y0)**2) / (4 * sigma**2))
    phase = np.exp(1j * (px*(X - x0) + py*(Y - y0)))
    return (norm * gauss * phase).flatten()

def laplacian_2d(N, L):
    L1 = sps.diags([1, -2, 1], [-1, 0, 1], (N, N), format='csr')
    return (sps.kron(L1, sps.eye(N)) + sps.kron(sps.eye(N), L1)) / (L/N)**2

def generate_stream(params):
    L, N, T, dt = params['L'], params['N'], params['T'], params['dt']
    x = np.linspace(0, L, N)
    y = np.linspace(0, L, N)
    X, Y = np.meshgrid(x, y)

    psi0 = init_psi(X, Y, params['x0'], params['y0'],
                    params['sigma'], params['px'], params['py']).flatten()
    V = np.zeros(N * N, dtype=np.float64)
    V = well_override(V, params['V_active'], N)

    L2D = laplacian_2d(N, L).tocsr()
    def dpsi_dt(t, psi):
        return -1j * (-L2D.dot(psi) + V*psi)
    solver = RK23(dpsi_dt, t0=0.0, y0=psi0, t_bound=T, max_step=dt)

    fig, ax = plt.subplots(figsize=(5,5))
    im = ax.imshow(np.abs(psi0.reshape(N,N))**2,
                   origin='lower', extent=[0,L,0,L], cmap='viridis')
    txt = ax.text(0.05, 0.95, '', transform=ax.transAxes, color='white')

    cm_map = {
        'red': ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        'green': ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        'blue': ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        'alpha': ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
    }
    v_map = matplotlib.colors.LinearSegmentedColormap('v_map', cm_map)
    im2 = ax.imshow(V.reshape(N,N), extent=[0, L, 0, L], origin='lower', cmap=v_map,
                vmin=0, vmax=np.max(V), zorder=2, alpha=0.75)

    plt.close(fig)

    next_frame_t = dt
    boundary = "--frame"
    while solver.status == 'running':
        while solver.t < next_frame_t and solver.status == 'running':
            solver.step()

        psi = solver.y
        t_now = solver.t

        im.set_data(np.abs(psi.reshape(N,N))**2)
        norm = matplotlib.colors.Normalize(vmin=0, vmax=np.max(im.get_array()))
        im.set_norm(norm)
        txt.set_text(f"t={t_now:.2f}")
        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        buf.seek(0)
        frame = buf.read()
        yield (
            f"{boundary}\r\n"
            "Content-Type: image/png\r\n\r\n"
        ).encode('utf-8') + frame + b"\r\n"

        next_frame_t += dt

from urllib.parse import quote_plus

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        params = parse_params(request.form)
        qs_items = [f"{k}={v}" for k,v in params.items() if k!='V_grid']
        vg = request.form.get('V_grid','')
        if vg:
            qs_items.append(f"V_grid={quote_plus(vg)}")
        qs = "&".join(qs_items)
        CURRENT_PARAMS.update(params)
        param_show = {k: v for k, v in params.items() if (k != 'V_grid' and k != 'V_active')}
        return render_template('stream.html', qs=qs, params=param_show)
    return render_template('index.html', params=CURRENT_PARAMS)

@app.route('/stream')
def stream():
    params = parse_params(request.args)
    return Response(generate_stream(params),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)