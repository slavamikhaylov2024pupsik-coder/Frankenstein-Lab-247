import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def calculate_efficiency(radius, bend_angle):
    base_efficiency = 0.945
    entropy_penalty = (1 / (radius * 0.1)) + (bend_angle / 180) * 0.02
    return base_efficiency - entropy_penalty

smiles_list = ["CCCCC1=C(C=C2C=C3C=CC=C3C(=C2C1)CCCC)CCCC", 
               "C1=CC=C(C=C1)N(C2=CC=CC=C2)C3=CC=C(C=C3)C4=CC=C(C=C4)N(C5=CC=CC=C5)C6=CC=CC=C6"]

radii = [100, 150, 200, 250, 300, 350]
headers = ["Radius_nm", "Angle_deg", "Quantum_Efficiency", "Mol_Weight", "State", "Status"]

print(f"{headers[0]:<12} {headers[1]:<10} {headers[2]:<20} {headers[3]:<12} {headers[4]:<8} {headers[5]:<8}")
print("-" * 85)

for r in radii:
    eff = calculate_efficiency(r, 45)
    mol = Chem.MolFromSmiles(smiles_list[0])
    mw = Descriptors.MolWt(mol)
    print(f"{r:<12} {45:<10} {round(eff, 4):<20} {round(mw, 2):<12} {'Stable':<8} {'Active':<8}")

dt = 0.1
t = np.arange(0, 100, dt)
spikes = np.random.poisson(0.05 * dt, len(t))
print(f"\nSimulation flux density: {np.sum(spikes)/len(t):.4f} spikes/ms")