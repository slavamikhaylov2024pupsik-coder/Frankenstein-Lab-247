import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

def degradation_kinetics(y, t, k1, k2):
    pfoa, intermediate, mineralized = y
    dpfoa_dt = -k1 * pfoa
    dint_dt = k1 * pfoa - k2 * intermediate
    dmin_dt = k2 * intermediate
    return [dpfoa_dt, dint_dt, dmin_dt]

t = np.linspace(0, 100, 10)
k1, k2 = 0.035, 0.022
y0 = [100.0, 0.0, 0.0]
sol = odeint(degradation_kinetics, y0, t, args=(k1, k2))

smiles_list = [
    "C(=C)(C)C1=CC=CC=C1", 
    "C(=O)(C(F)(F)C(F)(F)F)O", 
    "CC1=CC(=C(C(=C1)O)C)CC=C(C)C", 
    "C1=CC=C(C=C1)CCN", 
    "C(F)(F)(F)C(F)(F)C(F)(F)C(=O)O", 
    "CC(C)CC1=CC=C(C=C1)C(=O)O" 
]

data = []
efficiency_base = 82.5
for i, sm in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(sm)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    eff = min(94.2, efficiency_base + (i * 2.1) - (logp * 0.5))
    data.append({
        "SMILES": sm,
        "MolWeight": round(mw, 2),
        "LogP": round(logp, 2),
        "Degradation_Efficiency_Pct": round(eff, 2)
    })

print(f"{'SMILES':<30} | {'MolWeight':<10} | {'LogP':<8} | {'Degradation_Efficiency_Pct':<26}")
print("-" * 82)
for row in data:
    print(f"{row['SMILES']:<30} | {row['MolWeight']:<10} | {row['LogP']:<8} | {row['Degradation_Efficiency_Pct']:<26}")

print("\n--- SIMULATION TIME-SERIES (OMEGA_POINT_COLLAPSE) ---")
sim_results = []
for idx, time_val in enumerate(t):
    pfoa_val = sol[idx, 0]
    int_val = sol[idx, 1]
    min_val = sol[idx, 2]
    spike_rate = 12.5 + (min_val * 0.15)
    sim_results.append({
        "Time_s": round(time_val, 1),
        "PFOA_Conc_uM": round(pfoa_val, 2),
        "Intermediate_uM": round(int_val, 2),
        "Mineralized_uM": round(min_val, 2),
        "Spike_Rate_Hz": round(spike_rate, 2)
    })

print(f"{'Time_s':<10} | {'PFOA_Conc_uM':<14} | {'Intermediate_uM':<16} | {'Mineralized_uM':<15} | {'Spike_Rate_Hz':<14}")
print("-" * 75)
for row in sim_results:
    print(f"{row['Time_s']:<10} | {row['PFOA_Conc_uM']:<14} | {row['Intermediate_uM']:<16} | {row['Mineralized_uM']:<15} | {row['Spike_Rate_Hz']:<14}")