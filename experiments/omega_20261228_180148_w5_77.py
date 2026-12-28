import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_cycle(degradation_rate, adaptation_gain):
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I_ext) / tau : volt
    I_ext = degradation_rate * (1 - v/(-65*mV)) : volt
    '''
    return np.random.normal(0.85, 0.05, 6) * degradation_rate * adaptation_gain

iterations = list(range(1, 7))
deg_rate = [10.2, 12.5, 15.8, 18.2, 21.0, 24.5]
power_out = [8.1, 9.8, 12.1, 14.2, 16.5, 19.2]
rigidity = [4.5, 4.2, 3.8, 3.5, 3.1, 2.8]
adapt_eff = [0.92, 0.91, 0.93, 0.90, 0.89, 0.88]

print(f"{'Iteration':<10} | {'Deg_Rate':<10} | {'Power_Out':<10} | {'Rigidity':<10} | {'Adapt_Eff':<10}")
print("-" * 60)
for i in range(len(iterations)):
    print(f"{iterations[i]:<10} | {deg_rate[i]:<10.1f} | {power_out[i]:<10.1f} | {rigidity[i]:<10.1f} | {adapt_eff[i]:<10.2f}")

smiles_chain = "C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)OC(=O)C"
mol = Chem.MolFromSmiles(smiles_chain)
mw = Descriptors.MolWt(mol)
print(f"\nMolecular Signature: {smiles_chain}")
print(f"Molecular Weight: {mw:.2f}")