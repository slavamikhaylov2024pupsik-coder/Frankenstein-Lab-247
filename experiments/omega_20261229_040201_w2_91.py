import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_list = [
    "C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F", 
    "C=C(F)F",                                  
    "CC(=O)NC1=CC=C(C=C1)O",                    
    "C1=CC=C(C=C1)O",
    "CCO"
]

mol_data = []
for s in smiles_list:
    m = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(m)
    logp = Descriptors.MolLogP(m)
    mol_data.append({"SMILES": s, "MW": round(mw, 2), "LogP": round(logp, 2)})

time_steps = np.linspace(0, 10, 5)
initial_pollutant = 100.0 
degradation_rate = 0.314
concentration_curve = initial_pollutant * np.exp(-degradation_rate * time_steps)
efficiency = (1.0 - concentration_curve / initial_pollutant) * 90.0

results = []
for i in range(len(time_steps)):
    results.append({
        "Time_s": round(time_steps[i], 2),
        "Pollutant_ppm": round(concentration_curve[i], 3),
        "Degrad_Eff_Pct": round(efficiency[i], 2),
        "MW": mol_data[i]["MW"],
        "LogP": mol_data[i]["LogP"],
        "Active_SMILES": smiles_list[i],
        "System_State": "STABLE"
    })

print(f"{'Time_s':<8} | {'Pollutant_ppm':<14} | {'Degrad_Eff_Pct':<15} | {'MW':<8} | {'LogP':<6} | {'System_State'}")
print("-" * 75)
for r in results:
    print(f"{r['Time_s']:<8} | {r['Pollutant_ppm']:<14} | {r['Degrad_Eff_Pct']:<15} | {r['MW']:<8} | {r['LogP']:<6} | {r['System_State']}")