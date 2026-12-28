import numpy as np
from rdkit import Chem
from brian2 import *

# Molecular representation
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)N=C2C=CC(=CC2=O)C3=CC=CC=C3')
atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]

# Spiking neural architecture (LIF model)
def simulate_neural_nodes():
    start_scope()
    tau = 10*ms
    eqs = '''dv/dt = (1-v)/tau : 1'''
    neurons = NeuronGroup(len(atoms), eqs, threshold='v>0.8', reset='v=0')
    neurons.v = 'rand()'
    mon = SpikeMonitor(neurons)
    run(100*ms)
    
    # Generate data table
    print(f"{'Atom Index':<12} | {'Symbol':<8} | {'Spike Count':<12}")
    print("-" * 38)
    for i in range(len(atoms)):
        spike_count = len(mon.spike_trains()[i])
        print(f"{i:<12} | {atoms[i]:<8} | {spike_count:<12}")

if __name__ == "__main__":
    simulate_neural_nodes()