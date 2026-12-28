import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as nx

smiles_core = "C(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)C(=O)O"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

time_steps = np.linspace(0, 50, 6)
def degrade_pfas(t, Vmax=1.2, Km=0.3):
    concentration = 100.0 * (1.0 - (Vmax * t) / (Km + t + 1e-5)) + np.random.normal(0, 0.5, len(t))
    return np.clip(concentration, 10.0, 90.0)

pfas_levels = degrade_pfas(time_steps)
efficiency_metrics = 100.0 - pfas_levels

results_data = []
for i, t_val in enumerate(time_steps):
    results_data.append({
        "Time_s": round(float(t_val), 2),
        "PFOA_Remaining_uM": round(float(pfas_levels[i]), 2),
        "Degradation_Efficiency_pct": round(float(efficiency_metrics[i]), 2),
        "MW_SMILES": round(float(mw), 2),
        "LogP_Target": round(float(logp), 2)
    })

print(f"{'Time_s':<10} {'PFOA_Rem':<12} {'Eff_pct':<10} {'MW':<10} {'LogP':<10}")
for row in results_data:
    print(f"{row['Time_s']:<10.2f} {row['PFOA_Remaining_uM']:<12.2f} {row['Degradation_Efficiency_pct']:<10.2f} {row['MW_SMILES']:<10.2f} {row['LogP_Target']:<10.2f}")