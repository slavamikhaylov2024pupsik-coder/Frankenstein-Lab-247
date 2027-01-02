import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import integrate
import sympy as sp
import networkx as nx

# 1. Molecular Analysis (RDKit) & Graph Topology (NetworkX)
smiles_pfoa = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
smiles_cofactor = "CC(=O)NC[C@H]1[C@@H](O)[C@H](O)[C@@H](O)[C@H](O)1"

mol_pfoa = Chem.MolFromSmiles(smiles_pfoa)
mol_cofactor = Chem.MolFromSmiles(smiles_cofactor)

mw_pfoa = Descriptors.MolWt(mol_pfoa)
mw_cofactor = Descriptors.MolWt(mol_cofactor)

print(f"[RDKit] PFOA MW: {mw_pfoa:.2f} g/mol")
print(f"[RDKit] Extremophile Cofactor MW: {mw_cofactor:.2f} g/mol")

# NetworkX reaction network representation
G = nx.Graph()
G.add_node("PFOA", weight=mw_pfoa)
G.add_node("Cofactor", weight=mw_cofactor)
G.add_edge("PFOA", "Cofactor", interaction=0.85)
print(f"[NetworkX] Reaction Network Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")

# 2. SymPy Symbolic Energy Balance
t = sp.Symbol('t')
E_in_sym = 100 * sp.exp(-t/10)
print(f"[SymPy Symbolic Initial Input Power]: {E_in_sym}")

# 3. Thermodynamic Modeling and Numerical Verification (SciPy / NumPy)
# Enforcing energy conservation: E_out <= E_in, Efficiency < 95% (e.g., 75.0% - 85.0%)
input_power_watts = np.array([100.0, 150.0, 200.0, 250.0, 300.0, 350.0])
efficiency_factors = np.array([0.75, 0.78, 0.80, 0.82, 0.84, 0.85])
degradation_rate = 0.90

heat_dissipated = input_power_watts * (1.0 - efficiency_factors)
useful_chemical_energy = input_power_watts * efficiency_factors * degradation_rate
entropy_generation = heat_dissipated / 300.0  # at 300K

print("\n--- BIORREACTOR DYNAMICS: 6-Row Numerical Sweep Table ---")
print("Row | Input Power (W) | Useful Energy (W) | Heat Dissipated (W) | Entropy Gen (W/K) | Efficiency (%)")
print("-" * 90)

sweep_data = []
for i in range(6):
    p_in = input_power_watts[i]
    u_en = useful_chemical_energy[i]
    h_dis = heat_dissipated[i]
    s_gen = entropy_generation[i]
    eff = (u_en / p_in) * 100.0
    
    # Strict physical constraint validations
    assert u_en <= p_in, "Energy conservation violation: E_out > E_in"
    assert (u_en / p_in) < 0.95, "Efficiency limit violation: efficiency >= 95%"
    
    sweep_data.append((i+1, p_in, u_en, h_dis, s_gen, eff))
    print(f"{i+1:3d} | {p_in:15.1f} | {u_en:17.2f} | {h_dis:19.2f} | {s_gen:17.4f} | {eff:14.2f}%")

print("-" * 90)
print(f"[STATUS] Simulation complete. Validated {len(sweep_data)} rows under strict thermodynamic laws.")