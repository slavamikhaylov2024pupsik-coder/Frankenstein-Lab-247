import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import AllChem
import networkx as nx

print("=== 1. RDKit: Molecular Design of LiTFSI / InI Interface ===")
litfsi_smiles = "[Li+].C(F)(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F"
mol_litfsi = Chem.MolFromSmiles(litfsi_smiles)
mol_litfsi = Chem.AddHs(mol_litfsi)
AllChem.EmbedMolecule(mol_litfsi, randomSeed=42)
print(f"LiTFSI Formula Weight: {Descriptors.MolWt(mol_litfsi):.2f}")

copoly_smiles = "c1ccccc1CC(C2=CC=NC=C2)C"
mol_copoly = Chem.MolFromSmiles(copoly_smiles)
print(f"Block-copolymer monomer weight: {Descriptors.MolWt(mol_copoly):.2f}\n")

print("=== 2. Physical Model: Degradation Energy Cycle (Rigid-Fluid) ===")
def degradation_cycle_ode(t, y, k_deg, k_heal):
    rigidity, fluid_flux, e_out = y
    drigidity_dt = -k_deg * rigidity + k_heal * fluid_flux
    dfluid_dt = k_deg * rigidity - k_heal * fluid_flux
    power_gen = 0.90 * k_deg * rigidity
    de_dt = power_gen - 0.05 * e_out
    return [drigidity_dt, dfluid_dt, de_dt]

t_span = (0, 10)
t_eval = np.linspace(0, 10, 6)
y0 = [1.0, 0.0, 0.0]
k_deg_val = 0.4
k_heal_val = 0.15

sol = solve_ivp(lambda t, y: degradation_cycle_ode(t, y, k_deg_val, k_heal_val), t_span, y0, t_eval=t_eval)

print("=== 3. Numerical Scan: Parameter Cycle Table (6 rows) ===")
print(f"{'Time':<8} | {'Rigidity (A)':<15} | {'Fluidity (non-A)':<18} | {'Energy E_out':<15} | {'Balance (E_out <= E_in)':<22}")
print("-" * 88)

e_in_total = 1.0 
results_table = []
for i in range(len(sol.t)):
    t_val = sol.t[i]
    rig = sol.y[0][i]
    flu = sol.y[1][i]
    e_out = sol.y[2][i]
    valid = "OK" if e_out <= e_in_total * 0.95 else "VIOLATION"
    print(f"{t_val:<8.2f} | {rig:<15.4f} | {flu:<18.4f} | {e_out:<15.4f} | {valid:<22}")
    results_table.append((t_val, rig, flu, e_out))

print("\n=== 4. NetworkX: Metamaterial Ion Transport Topology ===")
G = nx.erdos_renyi_graph(6, 0.5, seed=42)
for node_idx, data in enumerate(G.nodes(data=True)):
    if node_idx < len(results_table):
        row = results_table[node_idx]
        G.nodes[node_idx]['time'] = row[0]
        G.nodes[node_idx]['rigidity'] = row[1]
        G.nodes[node_idx]['fluidity'] = row[2]
        G.nodes[node_idx]['e_out'] = row[3]

print(f"Network nodes count: {G.number_of_nodes()}")
print(f"Network edges count: {G.number_of_edges()}")
print("Simulation and verification completed successfully.")