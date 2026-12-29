import numpy as np
import sympy as sp
from brian2 import *
from rdkit import Chem

def simulate_degradation_neuromorphic(d_rate_array):
    results = []
    for d_rate in d_rate_array:
        v_th = 0.5 + (0.15 * d_rate)
        e_in = 1.0  
        spike_efficiency = 0.85 * (1.0 / (1.0 + d_rate)) 
        e_out = e_in * spike_efficiency
        results.append([d_rate, v_th, e_in, e_out, spike_efficiency])
    return results

d_rates = np.linspace(0.01, 0.1, 6)
data = simulate_degradation_neuromorphic(d_rates)

print(f"{'Degradation_Rate':<18} {'Threshold_V':<15} {'E_In':<10} {'E_Out':<10} {'Efficiency':<12}")
for row in data:
    print(f"{row[0]:<18.4f} {row[1]:<15.4f} {row[2]:<10.2f} {row[3]:<10.4f} {row[4]:<12.4f}")

smiles_complex = "O=[Fe]1(O[Si](O1)(O)O)"
mol = Chem.MolFromSmiles(smiles_complex)
print(f"\nAnalyzed Molecular Catalyst SMILES: {smiles_complex}")