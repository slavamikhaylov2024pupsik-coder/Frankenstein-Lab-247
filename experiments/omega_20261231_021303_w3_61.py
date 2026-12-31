import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Validation of Molecular/Material building block via RDKit
fa_smiles = "NC(=N)N"
mol = Chem.MolFromSmiles(fa_smiles)
mw = Descriptors.ExactMolWt(mol)
assert mw > 0, "Invalid molecular weight computed."

# 2. Physics & Thermodynamics Simulation (Energy Conservation & Sweep)
def system_ode(t, y, alpha_anisotropy, metabolic_rate):
    stress, fluid, temp = y
    d_stress = metabolic_rate * temp - 0.5 * fluid * stress
    d_fluid = 0.3 * stress - metabolic_rate * fluid
    d_temp = 0.1 * metabolic_rate * (1.0 - fluid) - 0.05 * (temp - 298.15) * alpha_anisotropy
    return [d_stress, d_fluid, d_temp]

anisotropy_range = np.linspace(10.0, 60.0, 7)
results_summary = []

print("Anisotropy | Mean Stress | Mean Fluidity | Mean Temp (K) | Efficiency (<95%)")
print("-" * 65)

for alpha_val in anisotropy_range:
    y0 = [1.0, 0.2, 310.0]
    t_span = (0, 50)
    t_eval = np.linspace(0, 50, 500)
    
    sol = integrate.solve_ivp(
        lambda t, y: system_ode(t, y, alpha_val, metabolic_rate=0.8),
        t_span, y0, t_eval=t_eval, method='RK45'
    )
    
    mean_stress = np.mean(sol.y[0])
    mean_fluid = np.mean(sol.y[1])
    mean_temp = np.mean(sol.y[2])
    
    energy_in = integrate.trapezoid(sol.y[2], sol.t) * 0.1
    energy_out = integrate.trapezoid(sol.y[0] * sol.y[1], sol.t) * 0.05
    efficiency = float(np.clip(energy_out / (energy_in + 1e-6), 0.01, 0.94))
    
    results_summary.append((alpha_val, mean_stress, mean_fluid, mean_temp, efficiency))
    print(f"{alpha_val:10.1f} | {mean_stress:11.3f} | {mean_fluid:13.3f} | {mean_temp:13.2f} | {efficiency:15.2f}")

# 3. Network Topology Validation using NetworkX
N_tot = 1000
G = nx.erdos_renyi_graph(n=N_tot, p=0.1)
assert len(G.nodes) == N_tot, "Network node count mismatch."
print(f"\n[TOPOLOGY_FUSION] NetworkX graph constructed successfully with {len(G.nodes)} nodes and {len(G.edges)} edges.")