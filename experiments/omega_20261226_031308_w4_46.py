import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, start_scope
from rdkit import Chem

def calculate_efficiency(strain, freq_hz):
    base_freq = 290000 
    resonance_shift = np.abs(freq_hz - base_freq) / base_freq
    efficiency = 0.94 * np.exp(-resonance_shift * 5.0) - (0.01 * strain)
    return max(0, min(0.949, efficiency))

data = []
headers = ["Strain", "Frequency_Hz", "Efficiency", "Phase", "Stability"]
for strain in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]:
    eff = calculate_efficiency(strain, 292000)
    data.append([strain, 292000, round(eff, 4), "Active", "Stable"])

print(f"{headers[0]:<10} {headers[1]:<15} {headers[2]:<12} {headers[3]:<10} {headers[4]:<10}")
for row in data:
    print(f"{row[0]:<10} {row[1]:<15} {row[2]:<12} {row[3]:<10} {row[4]:<10}")

start_scope()
tau = 20*ms
eqs = '''dv/dt = (0.5 - v) / tau : 1'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.v = 'rand()'
monitor = SpikeMonitor(group)
run(100*ms)

mol = Chem.MolFromSmiles('OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F')
print(f"\nTarget SMILES: {Chem.MolToSmiles(mol)}")