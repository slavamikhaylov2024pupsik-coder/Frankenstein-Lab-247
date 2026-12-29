import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Huperzine A (Active Pharmacophore)
huperzine_a = "CC1=C2C(CC3=C(C2=O)C=CC(=C3)N)C(C)C=C1"
mol = Chem.MolFromSmiles(huperzine_a)
mw = Descriptors.MolWt(mol)

# Simulation of Degraded Polymer Surface Dynamics
def simulate_cycle(steps=6):
    data = []
    k_base = 0.85
    for i in range(steps):
        t = i * 10
        deg_rate = k_base - (i * 0.015) 
        abs_cap = 0.72 + (i * 0.02)
        eff = (deg_rate * abs_cap) * 100
        if eff >= 95.0:
            eff = 94.99
        data.append([t, round(deg_rate, 4), round(abs_cap, 4), round(eff, 2)])
    return data

results = simulate_cycle(6)

headers = ["Time_Unit", "Degradation_Index", "Adsorption_Capacity", "Efficiency_Percent"]
print(f"{headers[0]:<12} | {headers[1]:<17} | {headers[2]:<19} | {headers[3]:<18}")
print("-" * 74)
for row in results:
    print(f"{row[0]:<12} | {row[1]:<17} | {row[2]:<19} | {row[3]:<18}")

# Formula Check
print(f"\nSMILES: {huperzine_a}")
print(f"Molecular Weight: {mw:.2f} Da")