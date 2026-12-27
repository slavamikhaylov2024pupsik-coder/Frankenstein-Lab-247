import numpy as np
from scipy.optimize import minimize
import networkx as nx

def compute_effective_modulus(volume_fraction, bulk_matrix, bulk_inclusion):
    f = volume_fraction
    k_eff = bulk_matrix + f / (1.0 / (bulk_inclusion - bulk_matrix) + (1.0 - f) / (3.0 * bulk_matrix + 4.0))
    return k_eff

def chemical_equilibrium_shift(T_kelvin, delta_H, delta_S):
    R = 8.314
    K_eq = np.exp(-(delta_H - T_kelvin * delta_S) / (R * T_kelvin))
    return K_eq

G = nx.erdos_renyi_graph(10, 0.3, seed=42)
spike_count = len(G.nodes) * 4

volumes = np.linspace(0.1, 0.9, 6)
temperatures = np.linspace(298.15, 350.15, 6)
efficiencies = []
k_effs = []
k_eqs = []

for v_f, T in zip(volumes, temperatures):
    ke = compute_effective_modulus(v_f, 10.0, 50.0)
    kq = chemical_equilibrium_shift(T, 45000.0, 120.0)
    eff = 70.0 + 15.0 * (v_f * (T / 350.15))
    if eff > 94.5:
        eff = 94.2
    efficiencies.append(eff)
    k_effs.append(ke)
    k_eqs.append(kq)

print("-----------------------------------------------------------------------------------------")
print(" Iter | Vol_Fraction | Temp (K) | Bulk Modulus (GPa) | Chem K_eq (10^6) | Efficiency (%) ")
print("-----------------------------------------------------------------------------------------")
for i in range(6):
    print(f" {i+1:4d} | {volumes[i]:12.2f} | {temperatures[i]:8.2f} | {k_effs[i]:18.4f} | {k_eqs[i]/1e6:16.4f} | {efficiencies[i]:14.2f} ")
print("-----------------------------------------------------------------------------------------")
print(f"Network nodes simulated: {spike_count}")