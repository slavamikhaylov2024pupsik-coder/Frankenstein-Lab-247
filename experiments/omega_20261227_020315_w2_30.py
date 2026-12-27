import numpy as np
import sympy as sp
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

smiles_list = [
    "C1=CN=C(C=N1)C(F)(F)C(F)(F)F", 
    "c1nc(cn1)C(=O)NCC(F)(F)C(F)(F)F", 
    "C1=CN=C(C=N1)O" 
]

mw_list = []
logp_list = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw_list.append(Descriptors.ExactMolWt(mol))
    logp_list.append(Descriptors.MolLogP(mol))

t = sp.Symbol('t')
v = sp.Function('v')(t)
tau = 10.0
ode = sp.Eq(v.diff(t), (-v + 2.0 * sp.sin(2 * sp.pi * t / 100.0)) / tau)

def model_func(y, t):
    return (-y + 2.0 * np.sin(2 * np.pi * t / 100.0)) / 10.0

time_steps = np.linspace(0, 500, 10)
solution = odeint(model_func, 0.0, time_steps)
spike_counts = (np.abs(solution[:, 0]) > 0.5).astype(int) * 5 + 10

degradation_efficiency = 85.0 + 9.5 * (1.0 - np.exp(-time_steps / 200.0))
degradation_efficiency = np.clip(degradation_efficiency, 0.0, 94.8)

smiles_extended = (smiles_list * 4)[:10]
mw_extended = (mw_list * 4)[:10]
logp_extended = (logp_list * 4)[:10]

df_results = pd.DataFrame({
    "Time_ms": time_steps,
    "Simulated_Spikes": spike_counts,
    "Target_SMILES": smiles_extended,
    "Mol_Weight": mw_extended,
    "LogP": logp_extended,
    "Degradation_Efficiency_Pct": degradation_efficiency
})

print(df_results.to_string(index=False))