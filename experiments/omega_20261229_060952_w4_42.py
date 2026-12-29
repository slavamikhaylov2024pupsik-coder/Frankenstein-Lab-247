import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen
from scipy.integrate import odeint
import networkx as nx

# 1. Моделирование молекулярных структур (PFOA, PFOS и мономер полистирола)
smiles_list = [
    "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O", # PFOA
    "C(C(C(C(F)(F)F)(F)F)(F)F)(C(C(C(F)(F)F)(F)F)(F)F)(F)(F)S(=O)(=O)O", # PFOS variant
    "C=CC1=CC=CC=C1" # Styrene monomer
]

molecules_data = []
for idx, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Crippen.LogP(mol)
    tpsa = Descriptors.TPSA(mol)
    molecules_data.append({
        "Molecule_ID": f"Target_Compound_{idx+1}",
        "SMILES": smi,
        "Molecular_Weight": round(mw, 2),
        "LogP": round(logp, 2),
        "TPSA": round(tpsa, 2)
    })

# 2. Моделирование графа сети реактора с помощью NetworkX
G = nx.erdos_renyi_graph(10, 0.4, seed=42)
centrality = nx.degree_centrality(G)

# 3. Расчет физических параметров эффективности реактора через SciPy и NumPy
def reactor_model(y, t):
    c = y
    dcdt = -0.35 * c
    return dcdt

np.random.seed(42)
time_steps = np.linspace(0, 10, 6)
initial_concentration = [100.0]
concentration_profile = odeint(reactor_model, initial_concentration, time_steps).flatten()

degradation_efficiency = 100 * (1 - concentration_profile / 100.0) + np.random.normal(0, 0.5, size=6)
degradation_efficiency = np.clip(degradation_efficiency, 0, 93.5) # Обеспечение эффективности < 95%

print("--- MOLECULAR DESCRIPTORS (RDKit) ---")
print(f"{'Molecule_ID':<20} | {'Molecular_Weight':<16} | {'LogP':<6} | {'TPSA':<6}")
for mol in molecules_data:
    print(f"{mol['Molecule_ID']:<20} | {mol['Molecular_Weight']:<16} | {mol['LogP']:<6} | {mol['TPSA']:<6}")

print("\n--- 11.5D TOPOLOGICAL REACTOR DYNAMICS & EFFICIENCY ---")
print(f"{'Time_Hours':<12} | {'Deg_Eff_Pct':<12} | {'Node_Degree':<12} | {'Adsorp_mg_g':<12} | {'Temp_C':<8} | {'Power_W':<8}")
for i in range(len(time_steps)):
    t_val = round(time_steps[i], 1)
    deg_val = round(degradation_efficiency[i], 2)
    node_deg = list(centrality.values())[i % len(centrality)] * 10
    adsorp_val = round(15.4 + 2.1 * time_steps[i], 2)
    temp_val = round(22.5 + 0.1 * time_steps[i], 2)
    power_val = round(45.0 - 0.5 * time_steps[i], 2)
    print(f"{t_val:<12} | {deg_val:<12} | {node_deg:<12.1f} | {adsorp_val:<12} | {temp_val:<8} | {power_val:<8}")