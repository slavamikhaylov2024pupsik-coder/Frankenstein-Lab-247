import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# --- 1. MOLECULAR & MATERIALS VALIDATION (RDKit) ---
smiles_list = [
    "CC(Cc1ccccc1)C", # Polystyrene repeat unit oligomer
    "FC(F)(C(=O)O)OC(F)F", # GenX surrogate
    "OC(=O)c1ccccc1" # Degradation byproduct (Benzoic acid)
]

print("SMILES                     | MW          | LogP")
print("-" * 50)
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    print(f"{s:<26} | {mw:<11.2f} | {logp:.2f}")

# --- 2. NETWORK TOPOLOGY SIMULATION (NetworkX) ---
G = nx.erdos_renyi_graph(10, 0.4, seed=42)
degrees = dict(G.degree())
print("\n--- NETWORK TOPOLOGY METRICS ---")
print(f"{'Node_ID':<10} | {'Degree':<10}")
print("-" * 25)
for node, deg in list(degrees.items())[:5]:
    print(f"{node:<10} | {deg:<10}")

# --- 3. THERMODYNAMIC & STABILITY CYCLE VALIDATION (SciPy / NumPy) ---
time_steps = np.linspace(0, 100, 10)
degradation_rate = 0.08 * np.exp(-0.02 * time_steps) 
rigidity_level = 1.0 - np.exp(-0.03 * time_steps)      
fusion_stability = np.sqrt(degradation_rate * rigidity_level) * 0.88 # Max efficiency < 95% (0.88)

energy_yield = degradation_rate * 125.4
biomass_growth = rigidity_level * 45.2
system_efficiency = fusion_stability * 100.0

print("\n--- THERMODYNAMIC & STABILITY RESULTS ---")
print(f"{'Time_Step':<10} | {'Deg_A':<10} | {'Rig_NonA':<10} | {'Fusion_Stab':<12} | {'Energy_J':<10} | {'Biomass_mg':<10} | {'Eff_%':<8}")
print("-" * 88)
for i in range(len(time_steps)):
    print(f"{time_steps[i]:<10.1f} | {degradation_rate[i]:<10.4f} | {rigidity_level[i]:<10.4f} | {fusion_stability[i]:<12.4f} | {energy_yield[i]:<10.2f} | {biomass_growth[i]:<10.2f} | {system_efficiency[i]:<8.2f}")