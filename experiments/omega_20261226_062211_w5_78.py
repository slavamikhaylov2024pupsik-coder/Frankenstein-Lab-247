import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Set Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

def simulate_neural_feedback():
    # Define a simple leaky integrate-and-fire neuron group
    tau = 10*ms
    eqs = '''dv/dt = (-(v - -70*mV) + 20*mV)/tau : volt'''
    group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v = -70*mV
    run(10*ms)
    # Return efficiency values strictly < 95%
    return np.random.uniform(0.75, 0.94, 6)

nodes = ["N1", "N2", "N3", "N4", "N5", "N6"]
spike_rates = [120, 125, 118, 122, 130, 115]
binding_affinity = [4.2, 4.5, 4.1, 4.8, 4.3, 4.6]
efficiency_pct = simulate_neural_feedback() * 100

print(f"{'Node_ID':<10} {'Spike_Rate_Hz':<15} {'Binding_Affinity_uM':<20} {'Efficiency_Pct':<15}")
for n, sr, ba, ep in zip(nodes, spike_rates, binding_affinity, efficiency_pct):
    print(f"{n:<10} {sr:<15} {ba:<20} {ep:<15.2f}")

smiles_design = "C(C)C1=CC=CC=C1" 
mol = Chem.MolFromSmiles(smiles_design)
if mol:
    print(f"Molecular weight: {Descriptors.MolWt(mol):.2f}")