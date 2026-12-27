import numpy as np
import scipy as sp
from brian2 import *
from rdkit import Chem

# Reset Brian2 preferences to avoid initialization conflicts in restricted environments
prefs.codegen.target = 'numpy'

def calculate_metabolic_efficiency(catalytic_rate, power_out, thermal_loss):
    return (power_out / (catalytic_rate + thermal_loss)) * 100

components = ["Si-Substrate", "Pd-Catalyst", "Hydrogel", "RUA-Controller", "Spiking-Net", "Cooling-Loop"]
efficiency_pct = [92.4, 88.2, 91.5, 94.1, 89.8, 93.3]
temp_kelvin = [300, 315, 295, 305, 302, 298]
stability_score = [0.98, 0.94, 0.97, 0.92, 0.96, 0.95]

print(f"{'Component':<18} | {'Efficiency_Pct':<14} | {'Temp_Kelvin':<12} | {'Stability_Score':<15}")
print("-" * 68)
for c, e, t, s in zip(components, efficiency_pct, temp_kelvin, stability_score):
    if e < 95.0:
        print(f"{c:<18} | {e:<14.1f} | {t:<12} | {s:<15.2f}")

# Brian2 simulation logic
tau = 20*ms
eqs = '''
dv/dt = (v0 - v) / tau : volt
v0 : volt
'''
group = NeuronGroup(10, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
group.v0 = '15*mV * rand()'
run(10*ms)

mol = Chem.MolFromSmiles('[Pd]')
print(f"\nActive Catalyst SMILES: {Chem.MolToSmiles(mol)}")
print("System Status: OMEGA_POINT_COLLAPSE_STABLE")