import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_spiking_controller(n_neurons=100, duration=100*ms):
    start_scope()
    tau = 20*ms
    eqs = '''dv/dt = (-(v-10*mV) + I)/tau : volt; I : volt'''
    G = NeuronGroup(n_neurons, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='euler')
    G.v = 'rand()*20*mV'
    G.I = 'rand()*50*mV'
    M = SpikeMonitor(G)
    run(duration, report=None)
    return np.mean(M.count) / (duration/second)

def get_molecular_complexity():
    mol = Chem.MolFromSmiles('C1OC(CO)C(O)C1O')
    return Descriptors.MolWt(mol) / 100.0

def calculate_efficiency(firing_rate, complexity):
    base = 0.94
    loss = (firing_rate * 0.0001) + (complexity * 0.02)
    return base - loss

header = f"{'Node_ID':<10} | {'Firing_Hz':<12} | {'Complexity':<12} | {'Efficiency':<12} | {'Status':<10}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    fr = run_spiking_controller(i*20)
    comp = get_molecular_complexity() + (i * 0.05)
    eff = calculate_efficiency(fr, comp)
    status = "STABLE" if eff > 0.8 else "CRITICAL"
    print(f"{i:<10} | {fr:<12.2f} | {comp:<12.2f} | {eff:<12.4f} | {status:<10}")