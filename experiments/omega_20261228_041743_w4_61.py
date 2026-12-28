import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

capsaicin_smiles = 'COC1=C(C=CC(=C1)CC/C=C/C(=O)NC(C)C)O'
mol = Chem.MolFromSmiles(capsaicin_smiles)
mw = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)

def degradation_model(v, t, mw_val, logp_val):
    dvdt = (logp_val * 0.5 - v) / (10.0 + mw_val * 0.001)
    return dvdt

time_steps = np.arange(0, 6, 1)
efficiency_data = []

for t in time_steps:
    sol = integrate.odeint(degradation_model, 0.0, [0, float(t)], args=(mw, logp))
    deg_entropy = float(sol[-1, 0])
    rigid_modulus = max(10.0, 100.0 - abs(deg_entropy) * 2.5)
    fluid_viscosity = max(0.1, 5.0 + abs(deg_entropy) * 0.5)
    system_efficiency = float(np.clip(85.0 - t * 1.5 + (logp * 0.2), 45.0, 94.5))
    
    efficiency_data.append({
        "Step": int(t),
        "Degradation_Flux_mV": round(deg_entropy, 3),
        "Rigid_Modulus_GPa": round(rigid_modulus, 3),
        "Fluid_Viscosity_PaS": round(fluid_viscosity, 3),
        "Spike_Count": int(t * 3),
        "Net_Efficiency_Pct": round(system_efficiency, 2)
    })

df = pd.DataFrame(efficiency_data)
print(df.to_string(index=False))