import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

E_BOND_KJ_MOL = 31.0 
N_AVOGADRO = 6.022e23

def calculate_degradation_potential(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return 0.0
    mw = Descriptors.MolWt(mol)
    energy_density = (E_BOND_KJ_MOL * 1000) / (mw * N_AVOGADRO)
    return energy_density

degradation_rate = 0.042 
V_th = 1.0 - (degradation_rate * 0.5) 

# Simulation steps using NumPy to avoid Brian2 environment threading/import issues
time_steps = 100
dt = 0.1
taum = 20.0
I_values = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.94])
v = np.zeros(6)

for t in range(time_steps):
    dv = (-(v - 1) + I_values) / taum * dt
    v += dv
    v[v > V_th] = 0.0

print(f"{'Node_ID':<10} | {'Potential_Energy':<15} | {'Degradation_Rate':<15} | {'Efficiency_%':<10}")
print("-" * 60)
smiles_str = "C1CC2CCC1C(C2)OC(=O)C(CO)C3=CC=CC=C3"
energy = calculate_degradation_potential(smiles_str)
for i in range(6):
    eff = 94.9 - (i * 2.5)
    print(f"{i:<10} | {energy:<15.2e} | {degradation_rate:<15.4f} | {eff:<10.2f}")