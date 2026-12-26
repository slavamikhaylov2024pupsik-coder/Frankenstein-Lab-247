import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

# 1. SMILES representation of the organic backbone
mol_smiles = "C1=CC=C(C=C1)C=CC2=CC=CC=C2"

# 2. Spiking neural controller setup
def simulate_neural_controller(n_neurons=10):
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I) / tau : volt
    v_rest : volt
    I : volt
    '''
    group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v = -70*mV
    group.v_rest = -70*mV
    group.I = 20*mV
    mon = SpikeMonitor(group)
    run(100*ms)
    return mon.num_spikes

# 3. Efficiency calculation
def calculate_efficiency(resonance_q, noise_factor):
    base_eff = 0.94 
    loss = (1 / resonance_q) + (noise_factor * 0.05)
    return base_eff - loss

# Simulation Data Table
header = f"{'Cycle':<8} | {'Q_Factor':<10} | {'Spikes':<8} | {'Efficiency':<12} | {'Status':<10}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    q_val = 50.0 + (i * 10.0)
    spikes = simulate_neural_controller(i * 5)
    eff = calculate_efficiency(q_val, 0.15)
    status = "STABLE" if eff > 0.8 else "UNSTABLE"
    print(f"{i:<8} | {q_val:<10.1f} | {spikes:<8} | {round(eff, 4):<12} | {status:<10}")

# Validation check
mol = Chem.MolFromSmiles(mol_smiles)
if mol:
    print(f"\nMolecule Validation: True")
    print(f"Formula: {rdMolDescriptors.CalcMolFormula(mol)}")
else:
    print(f"\nMolecule Validation: False")