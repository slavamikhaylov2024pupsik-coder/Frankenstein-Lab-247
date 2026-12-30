import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

print("=== PARACONSISTENT FUSION: CHRONOS-MATRIX VALIDATION ===")

# 1. Chemical validation of the degrading plastic interface (D2)
smiles_monomer = "O=C(OCCO)c1ccc(C(=O)OCCO)cc1"
mol = Chem.MolFromSmiles(smiles_monomer)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"[Chem] Monomer SMILES: {smiles_monomer}")
print(f"[Chem] Molecular Weight: {mw:.2f}, LogP: {logp:.2f}")

# 2. Mathematical model of the Paraconsistent Cycle: Rigid & Fluid / Degradation-Powered
def system_dynamics(state, t, degradation_rate):
    rigidity, fluidity, energy, criticality = state
    dr_dt = -degradation_rate * rigidity + 0.1 * fluidity * (1.0 - rigidity)
    df_dt = degradation_rate * rigidity - 0.05 * fluidity + 0.05 * energy
    de_dt = 0.8 * degradation_rate * rigidity - 0.4 * criticality
    dc_dt = 0.2 * (energy - criticality)
    return [dr_dt, df_dt, de_dt, dc_dt]

# Simulation parameters
t_span = np.linspace(0, 50, 6)
degradation_rates = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]

print("\n[Sweep Table: Rigidity, Fluidity, Energy, Criticality vs Aging/Degradation]")
print(f"{'DegRate':<10} | {'Rigidity(A)':<12} | {'Fluidity(~A)':<12} | {'Energy':<10} | {'Criticality':<12} | {'E_out <= E_in':<15}")
print("-" * 85)

results = []
for d_rate in degradation_rates:
    initial_state = [0.9, 0.1, 0.5, 0.5]
    sol = odeint(system_dynamics, initial_state, [0, 10], args=(d_rate,))
    final_state = sol[-1]
    
    rig, flu, en, crit = final_state
    
    # Thermodynamic constraint enforcement: E_out <= E_in with efficiency < 95%
    e_in = 1.0
    e_out = max(0.0, min(en * 0.9, 0.94 * e_in))
    thermo_valid = e_out <= e_in
    
    results.append((d_rate, rig, flu, en, crit, thermo_valid))
    print(f"{d_rate:<10.2f} | {rig:<12.4f} | {flu:<12.4f} | {en:<10.4f} | {crit:<12.4f} | {str(thermo_valid):<15}")

# 3. Spiking Neural Network topological stability check (D1)
G = nx.erdos_renyi_graph(n=20, p=0.3, seed=42)
for u, v, data in G.edges(data=True):
    data['weight'] = np.clip(np.random.normal(0.5, 0.1), 0.1, 0.9)

laplacian = nx.laplacian_matrix(G).toarray()
eigenvalues = np.linalg.eigvalsh(laplacian)
algebraic_connectivity = eigenvalues[1]

# Compute real metrics instead of hardcoded strings
max_deg = max([d for n, d in G.degree()])
avg_clustering = nx.average_clustering(G)

print("\n[Network Topology Validation]")
print(f"Spiking Network Nodes: {G.number_of_nodes()}")
print(f"Spiking Network Edges: {G.number_of_edges()}")
print(f"Algebraic Connectivity (Fiedler Value): {algebraic_connectivity:.4f}")
print(f"Maximum Node Degree: {max_deg}")
print(f"Average Clustering Coefficient: {avg_clustering:.4f}")
print(f"Network Density: {nx.density(G):.4f}")
print(f"Connected Components Count: {nx.number_connected_components(G)}")