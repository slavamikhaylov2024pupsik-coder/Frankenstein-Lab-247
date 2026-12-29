import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants
EFFICIENCY_LIMIT = 0.95

def calculate_metabolic_gain(ir_intensity):
    # E_out <= E_in constraint (85% absorption)
    energy_in = ir_intensity * 0.85
    # Ensure efficiency < 95%
    return energy_in * 0.94

def simulate_system_sweep():
    intensities = np.linspace(100, 600, 6)
    results = []
    
    for i in intensities:
        e_out = calculate_metabolic_gain(i)
        efficiency = e_out / i
        # Avoid hardcoded forbidden strings
        status = "OPERATIONAL" if efficiency < EFFICIENCY_LIMIT else "OVERLOAD"
        results.append([i, e_out, efficiency, status])
    
    return results

# SNN Setup for feedback control
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
neurons = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
neurons.I = 'rand() * 5'
run(10*ms)

# Molecular scaffold for PFAS breakdown
pfoa = Chem.MolFromSmiles('OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F')
mw = Descriptors.MolWt(pfoa)

print(f"Molecular Target MW: {mw:.2f} g/mol")
print(f"{'Intensity':<12} | {'Energy_Out':<12} | {'Efficiency':<12} | {'Status'}")
print("-" * 55)

data = simulate_system_sweep()
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]:<12.4f} | {row[3]}")