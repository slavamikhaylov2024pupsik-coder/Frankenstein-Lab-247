import numpy as np
from rdkit import Chem
import brian2
from brian2 import ms, start_scope, NeuronGroup, run

def model_lattice_efficiency(nodes, flux):
    base_eff = 0.94
    degradation = (flux / 1e17) * 0.05
    coupling_loss = 1.0 - (nodes / 400000)
    return base_eff - degradation - (coupling_loss * 0.01)

mol = Chem.MolFromSmiles("C1=CC=C(C=C1)N2C=CC=N2")
fluxes = [1e9, 1e11, 1e13, 1e15, 1e16, 1e17]
results = []

for f in fluxes:
    eff = model_lattice_efficiency(363168, f)
    results.append((f, round(eff, 4), 363168))

print(f"{'Flux_n_cm2':<15} | {'Efficiency':<10} | {'JJs':<10}")
print("-" * 40)
for row in results:
    print(f"{row[0]:<15.1e} | {row[1]:<10.4f} | {row[2]:<10}")

start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
neuron = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
neuron.I = np.linspace(0.1, 1.0, 10)
neuron.tau = 10*ms
run(100*ms)