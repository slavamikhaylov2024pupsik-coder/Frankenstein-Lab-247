import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV, start_scope
from rdkit import Chem

def calculate_efficiency(q_factor, strain):
    return 0.94 - (0.01 * np.abs(q_factor - 1000) / 1000) - (0.005 * strain)

start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
I : volt
v_rest : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV

q_factors = np.linspace(800, 1200, 6)
strains = np.linspace(0.01, 0.05, 6)
results = []

for q, s in zip(q_factors, strains):
    eff = calculate_efficiency(q, s)
    results.append([q, s, eff, eff * 100])

print(f"{'Q-Factor':<15} | {'Strain':<10} | {'Efficiency':<15} | {'Yield %':<10}")
print("-" * 60)
for r in results:
    print(f"{r[0]:<15.1f} | {r[1]:<10.3f} | {r[2]:<15.4f} | {r[3]:<10.2f}")

mol = Chem.MolFromSmiles('[Fe]1([Mn])C=CC=C1.S[Mo]S')
if mol:
    print(f"\nDevice Material Descriptor (SMILES): {Chem.MolToSmiles(mol)}")