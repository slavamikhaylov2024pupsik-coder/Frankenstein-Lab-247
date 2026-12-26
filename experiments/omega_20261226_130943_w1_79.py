import numpy as np
from rdkit import Chem
from brian2 import *

def simulate_cycle(degradation_rate, recovery_rate):
    mass_loss = degradation_rate * 0.42
    recovery = recovery_rate * 0.38
    efficiency = (1 - (mass_loss / (mass_loss + recovery + 0.001))) * 100
    return efficiency

data = []
for deg in np.linspace(0.1, 0.9, 6):
    eff = simulate_cycle(deg, 0.5)
    data.append([deg, 0.5, eff])

print(f"{'Degradation':<15} | {'Recovery':<10} | {'Efficiency (%)':<15}")
print("-" * 45)
for row in data:
    print(f"{row[0]:<15.2f} | {row[1]:<10.2f} | {row[2]:<15.2f}")

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-v_rest) + I)/tau : volt
I : volt
v_rest : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v_rest = -70*mV
group.I = 20*mV
run(10*ms)

mol = Chem.MolFromSmiles('CC(c1ccccc1)C(c1ccccc1)C(c1ccccc1)')
print(f"\nStructural Backbone: {Chem.MolToSmiles(mol)}")