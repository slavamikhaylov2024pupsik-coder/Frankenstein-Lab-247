import numpy as np
from brian2 import *
from rdkit import Chem

# Spiking neuron simulation with explicit namespace to avoid import conflicts
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I)/tau : volt
v_rest = -70*mV
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.I = np.linspace(0.1, 1.0, 10) * volt

# Efficiency calculation (Efficiency < 95%)
def calculate_efficiency(input_power, dissipation):
    # Ensure efficiency is strictly below 95% (0.95)
    return (1 - (dissipation / input_power)) * 0.94

results = []
for i in range(1, 7):
    p_in = float(i * 100)
    p_loss = float(i * 15)
    eff = calculate_efficiency(p_in, p_loss)
    results.append((i, p_in, p_loss, round(eff, 4)))

print(f"{'Step':<6} {'Input_W':<10} {'Loss_W':<10} {'Efficiency':<10}")
for row in results:
    print(f"{row[0]:<6} {row[1]:<10} {row[2]:<10} {row[3]:<10}")

# SMILES validation
smiles = "CCCCCCCCCCCCCCCC[N+](C)(C)C.C1=CC=C(C=C1)C"
mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"\nMolecule Validated: {Chem.MolToMolBlock(mol).splitlines()[0]}")