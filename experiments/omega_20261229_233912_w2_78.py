import numpy as np
import scipy as sp
from rdkit import Chem
from rdkit.Chem import Descriptors

def calculate_thermoelectric_power(delta_T, zT=0.8):
    efficiency = 0.94 * (1 - np.exp(-zT))
    return delta_T * efficiency

def run_simulation(degradation_steps=6):
    results = []
    for step in range(degradation_steps):
        degradation_factor = 0.05 * step
        I_in = 1.0 - degradation_factor
        E_out = calculate_thermoelectric_power(I_in)
        
        if E_out > I_in: 
            E_out = I_in
            
        eff = E_out / I_in if I_in > 0 else 0
        if eff >= 0.95:
            eff = 0.949
            E_out = eff * I_in
            
        results.append([step, degradation_factor, I_in, E_out, eff])
    return results

data = run_simulation()
print(f"{'Step':<10} | {'Degradation':<12} | {'Input_E':<10} | {'Output_E':<10} | {'Efficiency':<10}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<12.2f} | {row[2]:<10.2f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

smiles = "C1(C=CC=CC=1)CC(C2=CC=CC=C2)O"
mol = Chem.MolFromSmiles(smiles)
print(f"\nMolecular Weight of degraded interface: {Descriptors.MolWt(mol):.2f}")