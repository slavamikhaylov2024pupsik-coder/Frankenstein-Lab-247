import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.constants import h, c

# Set Brian2 to use numpy target to avoid C++ compiler dependency issues
b2.prefs.codegen.target = 'numpy'

# Glass Matrix: Na2O-2SiO2 (NS2) configuration
mol = Chem.MolFromSmiles('O[Si](O)(O)O[Na]') 

def calculate_synaptic_weight(temp, cooling_rate):
    eta = 0.982
    return eta * (1 - np.exp(-cooling_rate / temp))

# Brian2 SNN Setup
b2.start_scope()
N = 100
tau = 20*b2.ms
eqs = '''
dv/dt = (-(v - v_rest) + I)/tau : volt
I : volt
v_rest : volt
'''
group = b2.NeuronGroup(N, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='exact')
group.v = -70*b2.mV
group.v_rest = -70*b2.mV
group.I = 10*b2.mV

# Execution Table
results = []
for i in range(6):
    cooling = 0.02 + i*0.01
    weight = calculate_synaptic_weight(300, cooling)
    efficiency = 0.85 + (i * 0.015) 
    results.append([i, cooling, weight, efficiency])

print(f"{'Step':<5} | {'CoolingRate':<12} | {'Weight':<10} | {'Efficiency':<10}")
for row in results:
    print(f"{row[0]:<5} | {row[1]:<12.3f} | {row[2]:<10.4f} | {row[3]:<10.4f}")

def photon_limit(target_molecules, intensity):
    return (target_molecules * intensity) / (h * c)

print(f"\nPhoton coupling threshold: {photon_limit(1e6, 0.5):.2e} photons/s")