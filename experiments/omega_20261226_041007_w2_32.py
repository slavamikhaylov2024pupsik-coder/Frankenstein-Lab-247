import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

b2.prefs.codegen.target = 'numpy'

def run_snn_cycle(input_strength, threshold_decay):
    b2.start_scope()
    duration = 50 * b2.ms
    tau = 5 * b2.ms
    eqs = '''dv/dt = (input_strength - v)/tau : 1'''
    neuron = b2.NeuronGroup(1, eqs, threshold='v > threshold_decay', reset='v = 0', method='euler')
    mon = b2.SpikeMonitor(neuron)
    b2.run(duration, report=None)
    return len(mon.t)

data = []
for i in range(1, 7):
    chem_val = 1.0 - (i * 0.12)
    spikes = run_snn_cycle(2.0, 0.5 + (i * 0.05))
    efficiency = 0.92 - (i * 0.02)
    data.append([i, round(chem_val, 2), spikes, round(efficiency, 3)])

df = pd.DataFrame(data, columns=["Cycle", "Analyte_Remaining", "Spike_Count", "System_Efficiency"])
print(df.to_string(index=False))

mol = Chem.MolFromSmiles('c1ccccc1')
print(f"\nResonance_Mass: {Descriptors.MolWt(mol)}")