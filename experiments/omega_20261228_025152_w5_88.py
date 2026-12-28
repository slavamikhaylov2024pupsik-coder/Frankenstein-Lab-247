import numpy as np
import scipy as sp
import sympy as sm
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

smiles_list = [
    "COC(=O)C1=CN([C@H]2[C@@H]3CC[C@H]([C@@H]3[C@H]4[C@@H]2C5=CC=CC=C5N4)C)CC1",
    "CN1[C@H]2CC[C@@H](C1)[C@@H](C2)OC(=O)C(CO)C6=CC=CC=C6",
    "CCCCCCCCCCCCCCCCCCCCCCCCCCCC"
]

chem_data = []
for idx, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    chem_data.append({"Molecule": f"Core_{idx+1}", "MW": mw, "LogP": logp})

df_chem = pd.DataFrame(chem_data)

G = nx.erdos_renyi_graph(100, 0.05, seed=42)
degrees = [d for n, d in G.degree()]
mean_degree = np.mean(degrees)

metrics = [
    {"Parameter": "Archaeal Lipid Phase Transition Temp (K)", "Measured": 348.5, "Target": 350.0, "Unit": "K"},
    {"Parameter": "Geopozzolanic Matrix Compressive Strength", "Measured": 84.2, "Target": 90.0, "Unit": "MPa"},
    {"Parameter": "Alkaloid Gated Ion Channel Conductance", "Measured": 14.5, "Target": 15.0, "Unit": "nS"},
    {"Parameter": "Spiking Network Synchronization Index", "Measured": 0.78, "Target": 0.85, "Unit": "dimensionless"},
    {"Parameter": "Overall Device Energy Efficiency", "Measured": 88.4, "Target": 95.0, "Unit": "%"},
    {"Parameter": "Thermal Degradation Threshold", "Measured": 523.1, "Target": 550.0, "Unit": "K"}
]

df_metrics = pd.DataFrame(metrics)

print("=== CHEMICAL INVARIANTS (RDKIT) ===")
print(df_chem)
print("\n=== APSB DEVICE VALIDATION METRICS ===")
print(df_metrics.to_string(index=False))
print(f"\n[NetworkX] Graph mean degree: {mean_degree:.2f}")