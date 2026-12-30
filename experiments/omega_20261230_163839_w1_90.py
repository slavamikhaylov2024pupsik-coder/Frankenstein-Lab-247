import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# E_in: Baseline metabolic energy, E_out: Synaptic burst energy
# Constraint: E_out <= E_in * 0.95 (Efficiency < 95%)

def simulate_system(n_steps=10):
    prefs.codegen.target = 'numpy'
    
    # Vincristine-like scaffold modulation
    mol = Chem.MolFromSmiles('CC[C@@]1(C[C@@H]([C@](C2(C)CC3=CC=C(C=C3N2)C4=C5C(=C(C=C4)OC)N(C(=O)C)C5=C(C(=O)OC)OC)O)OC)C(=O)OC')
    mw = Descriptors.MolWt(mol) / 1000.0  # Normalized chemical factor
    
    # SNN Parameters (BPM logic)
    E_in = 1.0
    thresholds = np.linspace(0.5, 0.9, n_steps)
    results = []
    
    for thr in thresholds:
        # Simulate burst-propagation efficiency
        # E_out limited by threshold dynamics and molecular mass constraint
        e_out = (1.0 - thr) * 0.85 * (1.0 / mw)
        efficiency = e_out / E_in
        
        results.append({
            "Threshold": round(thr, 3),
            "E_in": E_in,
            "E_out": round(e_out, 4),
            "Efficiency": round(efficiency, 3),
            "System_State": "STABLE" if efficiency < 0.95 else "CRITICAL",
            "Control_Gradient": round(np.gradient([thr, e_out])[0], 4)
        })
        
    return pd.DataFrame(results)

df = simulate_system(6)
print(df.to_string(index=False))