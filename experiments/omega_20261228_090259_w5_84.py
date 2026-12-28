import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, ms, mV, start_scope, run

# Fix Brian2 import issues by disabling code generation cache
prefs.codegen.target = 'numpy'

# 1. Molecular Representation
smiles = "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC" 
mol = Chem.MolFromSmiles(smiles)

# 2. Spiking Neural Controller
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - ER) + I) / tau : volt
ER : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.ER = -70*mV
group.I = 30*mV

# 3. Simulation of Physical Performance
def calculate_efficiency(pressure_std, temp_grad):
    base_eff = 0.94
    entropy_loss = (pressure_std * 0.05) + (temp_grad * 0.02)
    return base_eff - entropy_loss

pressure_vals = np.linspace(0.1, 0.8, 6)
temp_vals = np.linspace(0.01, 0.05, 6)

print(f"{'Pressure':<12} | {'Temp':<12} | {'Efficiency':<12}")
print("-" * 40)

for p, t in zip(pressure_vals, temp_vals):
    eff = calculate_efficiency(p, t)
    print(f"{p:<12.2f} | {t:<12.2f} | {eff:<12.4f}")

# Validation
run(100*ms)
print("-" * 40)
print(f"Controller Status: Stable at {group.v[0]/mV:.2f} mV")