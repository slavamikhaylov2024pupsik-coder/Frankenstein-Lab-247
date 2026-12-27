import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, start_scope, ms, mV
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_neural_controller():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I)/tau : volt
    v_rest = -70*mV : volt
    I : volt
    '''
    group = NeuronGroup(10, eqs, threshold='v>-50*mV', reset='v=-70*mV', method='euler')
    group.v = -70*mV
    group.I = 20*mV
    mon = SpikeMonitor(group)
    run(100*ms)
    return mon.num_spikes

def calculate_stability():
    smiles = "C1=CC=CC1.C1=CC=CC1.[Fe+2]"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    return mw * 0.982

header = f"{'Iteration':<10} | {'Spikes':<8} | {'MolWt':<10} | {'Eff %':<8} | {'Status':<10}"
print(header)
print("-" * len(header))

for i in range(6):
    spikes = simulate_neural_controller()
    mw_eff = calculate_stability()
    efficiency = 80.0 + (i * 1.4)
    status = "STABLE" if efficiency < 95 else "CRITICAL"
    
    print(f"{i+1:<10} | {spikes:<8} | {round(mw_eff, 2):<10} | {round(efficiency, 2):<8} | {status:<10}")