#pragma GCC optimize("Ofast")
#pragma GCC target("avx", "avx2", "bmi", "popcnt", "lzcnt")

#include<bits/stdc++.h>
#include<complex>
using namespace std;
using namespace std::complex_literals;
// #define double long double

const int MAXN = 1005;
const complex<double> I = 1i;
int n = 100; // number of grid points
double L = 1.0, T = 0.05, dt = 0.001;
// length, final time, time step

complex<double> psi[MAXN][MAXN]; // wave function
double V[MAXN][MAXN]; // potential

void init_psi() {
    // initial wave function - normalised Gaussian packet
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= n; j++) {
            double x = L * i / n;
            double y = L * j / n;
            psi[i][j] = exp(-((x - L/2)*(x - L/2) + (y - L/2)*(y - L/2)) / (2 * 0.1 * 0.1))
                * exp(I * 2.0 * (x - L/2));
        }
    }
    double sum = 0;
    for (int i = 1; i <= n; i++) for (int j = 1; j <= n; j++) sum += abs(psi[i][j]) * abs(psi[i][j]);
    for (int i = 1; i <= n; i++) for (int j = 1; j <= n; j++) psi[i][j] /= sqrt(sum);
}
void init_V() {
    // potential - square well
    for(int i = 1; i <= n; i++) for(int j = 1; j <= n; j++) V[i][j] = 0;
    for(int i = 0; i <= n+1; i++) V[i][0] = V[i][n+1] = 1e10;
    for(int j = 0; j <= n+1; j++) V[0][j] = V[n+1][j] = 1e10;
}
void init() {
    init_psi();
    init_V();
}

void write_psi() {
    for(int i = 1; i <= n; i++) {
        for(int j = 1; j <= n; j++) {
            cout << abs(psi[i][j])*abs(psi[i][j]) << " ";
        }
    }
    cout << "\n";
}

complex<double> new_psi[MAXN][MAXN];
void simulate() {
    // using Crank-Nicholson method
    // 2d time-dependent Schrödinger equation
    // i * hbar * d(psi)/dt = -hbar^2/(2*m) * Laplacian(psi) + V(psi)
    // hbar = 1, m = 1
    // Laplacian(psi) = d^2(psi)/dx^2 + d^2(psi)/dy^2
    // square potential well V(x,y) = 0, outside V(x,y) = inf
    write_psi();

    for(int t = 0; t < T/dt; t++) {
        cerr << t << " " << T/dt << "\n";
        // Crank-Nicholson method

        // write the 2d laplacian as a matrix

        for(int i = 0; i <= n+1; i++) new_psi[i][0] = new_psi[i][n+1] = 0;
        for (int j = 0; j <= n+1; j++) new_psi[0][j] = new_psi[n+1][j] = 0;
        for (int i = 1; i <= n; i++)
            for (int j = 1; j <= n; j++)
                psi[i][j] = new_psi[i][j];
        write_psi();
    }
}

int main() {
    cin.tie(0)->sync_with_stdio(false);
    cout.tie(0)->sync_with_stdio(false);
    freopen("sim.in", "r", stdin);
    freopen("sim.out", "w", stdout);
    cin >> L >> n >> T >> dt;
    init();
    simulate();
}