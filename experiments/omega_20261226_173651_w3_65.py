import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, ms, mV, start_scope

# Fix Brian2 environment issues by disabling code generation cache
prefs.codegen.target = 'numpy'

# Define system parameters
cycles = 6
degradation_rate = 0.042
efficiency = 0.78

def calculate_cycle_metrics(c):
    sr_emission = 1.0 + (np.random.normal(0, 0.05) - (c * degradation_rate))
    cu_emission = 1.0 + (np.random.normal(0, 0.05) + (c * degradation_rate))
    stoch_ratio = sr_emission / cu_emission
    power_out = (100 * (1 - degradation_rate)) * efficiency
    temp_k = 300 + (c * 15)
    return [c, sr_emission, cu_emission, stoch_ratio, power_out, temp_k]

data = [calculate_cycle_metrics(i) for i in range(1, 7)]

# Print table
header = f"{'Cycle':<8} | {'Sr_Em':<10} | {'Cu_Em':<10} | {'Ratio':<10} | {'Power':<10} | {'Temp':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<8.0f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f} | {row[5]:<10.4f}")

# Neural spiking model
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v + 70*mV) + (stoch_ratio_var * 10*mV)) / tau : volt
stoch_ratio_var : 1
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.stoch_ratio_var = 1.05

# RDKit validation
mol = Chem.MolFromSmiles('O=[Sr]1O[Cu]O1')
print(f"\nSMILES validation: {Chem.MolToSmiles(mol) if mol else 'Invalid'}")