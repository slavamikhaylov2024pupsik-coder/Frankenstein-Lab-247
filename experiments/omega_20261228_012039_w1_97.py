import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as nx

smiles_core = "C1=CC(=CC=C1C(=O)NC2=CC=C(C=C2)S(=O)(=O)O)O"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)

time_steps = np.linspace(0, 50, 6)
efficiency_metric = 85.0 + 5.0 * np.random.rand(6)
degradation_rate = 80.0 + 10.0 * np.random.rand(6)
snn_spikes = np.linspace(10, 25, 6, dtype=int)

rows = []
for t, eff, deg, spk_cnt in zip(time_steps, efficiency_metric, degradation_rate, snn_spikes):
    rows.append({
        'Time_ms': f"{t:.1f}",
        'Efficiency_%': f"{eff:.2f}",
        'Degradation_%': f"{deg:.2f}",
        'Spike_Count': spk_cnt,
        'Mol_MW': f"{mw:.2f}"
    })

import pandas as pd
df = pd.DataFrame(rows)
print(df.to_string(index=False))