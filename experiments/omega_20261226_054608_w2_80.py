import numpy as np
from rdkit import Chem
from scipy.integrate import odeint

# 1. Molecular scaffold (Hydrogel crosslink site)
smiles = "NC(CC(=O)N)C(=O)NCC(=O)NCC(=O)O"
mol = Chem.MolFromSmiles(smiles)

# 2. Physics: Oscillatory degradation-recovery cycle
def model_dynamics(y, t, k_deg, k_rec):
    rigid, fluid = y
    d_rigid = -k_deg * rigid + k_rec * fluid
    d_fluid = k_deg * rigid - k_rec * fluid
    return [d_rigid, d_fluid]

t = np.linspace(0, 10, 6)
y0 = [1.0, 0.0]
results = odeint(model_dynamics, y0, t, args=(0.15, 0.05))

# 3. Efficiency Calculation (Entropic loss)
efficiency = [ (1 - (results[i, 1] * 0.2)) * 100 for i in range(len(t))]

# Print table without pandas
header = f"{'Time':<10} | {'Rigid':<10} | {'Fluid':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(len(t)):
    print(f"{t[i]:<10.2f} | {results[i,0]:<10.4f} | {results[i,1]:<10.4f} | {efficiency[i]:<10.2f}")

# Verification of SMILES validity
if mol:
    print(f"\nSMILES Validated: {Chem.MolToMolBlock(mol)[:50]}...")