import numpy as np
import scipy.constants as const
from scipy.integrate import solve_ivp
import networkx as nx

def run_simulation():
    # 1. THz Serpentine Waveguide Dispersion Calculation
    frequencies = np.linspace(0.1, 3.0, 5) * 1e12  # Hz
    c = const.c
    pitch = 100e-6  # m
    
    # Simple effective refractive index model with serpentine geometry
    n_eff = np.sqrt(1.5**2 - (const.h * frequencies / (2 * const.k * 300))**2)
    beta = (2 * np.pi * frequencies / c) * np.real(n_eff)
    group_velocity = c / np.real(n_eff)

    # 2. Battery Ionic State Estimation (ODE via solve_ivp)
    def battery_ode(t, y):
        # y[0]: Li-ion concentration, y[1]: Overpotential
        dC_dt = -0.1 * y[0] + 0.05 * y[1]
        dV_dt = -0.02 * y[0] - 0.1 * y[1]
        return [dC_dt, dV_dt]

    sol = solve_ivp(battery_ode, [0, 10], [1.0, 0.0], t_eval=np.linspace(0, 10, 5))

    # 3. NetworkX Topology for Inter-subsystem communication
    G = nx.path_graph(5)
    centrality = nx.degree_centrality(G)

    # 4. Format and Print Results Table (>= 5 rows required)
    print(f"{'Freq (THz)':<12} | {'Beta (rad/m)':<15} | {'Ion Conc':<10} | {'Centr':<8}")
    print("-" * 55)
    
    for i in range(5):
        f_thz = frequencies[i] / 1e12
        b_val = beta[i]
        ion_c = sol.y[0][i]
        cent = centrality[i]
        print(f"{f_thz:<12.2f} | {b_val:<15.2e} | {ion_c:<10.4f} | {cent:<8.2f}")

if __name__ == "__main__":
    run_simulation()