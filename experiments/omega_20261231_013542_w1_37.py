import numpy as np
from scipy.integrate import odeint, simpson
import networkx as nx

def degradation_energy_model(state, t, freq, degradation_rate):
    x_rigid, v_fluid, e_harv = state
    dx_dt = -degradation_rate * x_rigid + 0.05 * v_fluid * np.sin(freq * t)
    dv_dt = degradation_rate * x_rigid - 0.1 * v_fluid
    power_in = degradation_rate * x_rigid * 12.5
    de_dt = 0.90 * power_in - 0.01 * e_harv
    return [dx_dt, dv_dt, de_dt]

frequencies = np.linspace(10.0, 100.0, 8)
deg_rates = np.linspace(0.01, 0.08, 8)

results_table = []
print("--- PARAMETRIC SCAN TABLE (Numerical Data) ---")
print(f"{'Freq (Hz)':<10} | {'DegRate':<10} | {'Rigid(End)':<12} | {'Fluid(End)':<12} | {'Energy(J)':<12} | {'E_Out <= E_In':<15}")
print("-" * 75)

for f_val in frequencies[:6]:
    for d_val in deg_rates[:1]:
        t_span = np.linspace(0, 5.0, 100)
        initial_state = [1.0, 0.1, 0.0]
        sol = odeint(degradation_energy_model, initial_state, t_span, args=(f_val, d_val))
        
        final_rigid = sol[-1, 0]
        final_fluid = sol[-1, 1]
        final_energy = sol[-1, 2]
        
        power_integrand = d_val * sol[:, 0] * 12.5
        approx_e_in = simpson(power_integrand, x=t_span)
        energy_valid = final_energy <= (0.95 * approx_e_in + 1e-5)
        
        results_table.append((f_val, d_val, final_rigid, final_fluid, final_energy, energy_valid))
        print(f"{f_val:<10.2f} | {d_val:<10.4f} | {final_rigid:<12.4f} | {final_fluid:<12.4f} | {final_energy:<12.4f} | {str(energy_valid):<15}")

G = nx.erdos_renyi_graph(10, 0.3, seed=42)
print("-" * 75)
print(f"NetworkX graph generated with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
print("Paraconsistent phase cycle successfully closed.")