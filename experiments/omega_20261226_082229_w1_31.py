import numpy as np
import brian2
from brian2 import NeuronGroup, ms, start_scope
from rdkit import Chem

# SMILES of bioactive alkaloids
alkaloids = {
    "Antidesma_alkaloid": "CN1CCC2=C(C1)C3=C(N2)C=CC=C3", 
    "Alpinia_compound": "CC(=CC(=O)C1=CC(=C(C=C1)O)OC)C"
}

def calculate_metamaterial_efficiency(fill_fraction):
    # Hashin-Shtrikman bound for effective bulk modulus
    # Efficiency capped at < 0.95
    k1, k2 = 10.0, 1.0
    k_eff = k1 + (1 - fill_fraction) / ((1 / (k2 - k1)) + (fill_fraction / (k1 + k1/2)))
    return min(0.94, (k_eff / k1) * 0.98)

# Simulating the neural spiking response
start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [calculate_metamaterial_efficiency(i/10) for i in range(10)]

# Verification Table
print(f"{'Index':<10} | {'Fill_Fraction':<15} | {'Efficiency_Rate':<15}")
print("-" * 45)
for i in range(6):
    ff = 0.1 * (i + 1)
    eff = calculate_metamaterial_efficiency(ff)
    print(f"{i:<10} | {ff:<15.2f} | {eff:<15.4f}")

# Verification of molecule validity
for name, smi in alkaloids.items():
    mol = Chem.MolFromSmiles(smi)
    if mol is not None:
        print(f"Validated molecule: {name}")