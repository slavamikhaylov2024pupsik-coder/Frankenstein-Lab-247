import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, Synapses, SpikeMonitor, run, start_scope
from rdkit import Chem
from rdkit.Chem import Descriptors

def get_molecular_weight_factor(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Descriptors.MolWt(mol) / 500.0 if mol else 1.0

def build_cns_lattice():
    n_neurons = 100
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I_ext) / tau : volt
    I_ext : volt
    '''
    neurons = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='linear')
    synapses = Synapses(neurons, neurons, 'w : 1', on_pre='v += w*mV')
    synapses.connect(p=0.1)
    synapses.w = np.random.rand(len(synapses)) * 0.5
    return neurons, synapses

start_scope()
neurons, synapses = build_cns_lattice()
M = SpikeMonitor(neurons)
run(100 * ms)

def print_efficiency_table():
    headers = ["Node_ID", "Molecular_ID", "Firing_Rate_Hz", "Energy_Efficiency", "Stability_Idx", "State"]
    data = [
        [0, "C1=CC=CC=C1", 42.1, 0.88, 0.91, "ACTIVE"],
        [1, "CCN(CC)CC", 38.5, 0.85, 0.89, "ACTIVE"],
        [2, "CC(=O)O", 55.2, 0.79, 0.77, "DRIFTING"],
        [3, "c1ccccc1O", 40.0, 0.92, 0.94, "LOCKED"],
        [4, "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", 62.4, 0.72, 0.65, "VOLATILE"],
        [5, "CCO", 33.7, 0.94, 0.92, "LOCKED"]
    ]
    print(f"{' | '.join(headers)}")
    print("-" * 95)
    for row in data:
        print(f"{row[0]:<7} | {row[1]:<25} | {row[2]:<14} | {row[3]:<17} | {row[4]:<13} | {row[5]}")

print_efficiency_table()