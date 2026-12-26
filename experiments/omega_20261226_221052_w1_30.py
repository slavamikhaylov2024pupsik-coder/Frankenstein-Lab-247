import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.optimize as opt
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import NeuronGroup, Synapses, SpikeMonitor, run, ms, mV, nS

smiles_str = "S[Hg]S"
molecule = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(molecule)
logp = Descriptors.MolLogP(molecule)

N_total = 100
eqs = '''
dv/dt = (-(v + 70*mV) + I_syn*nS) / (10*ms) : volt
I_syn : 1
'''

neurons = NeuronGroup(N_total, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
neurons.v = -70 * mV

synapses = Synapses(neurons, neurons, on_pre='v += 2*mV')
synapses.connect(p=0.15)

spikes = SpikeMonitor(neurons)
run(100 * ms)

def entropy_production(T, delta_q):
    k_B = 1.380649e-23
    return delta_q / T + k_B * np.log(1.0 + np.abs(delta_q))

T_kelvin = 353.15
heat_input = 0.05
s_prod = entropy_production(T_kelvin, heat_input)
actual_efficiency = 0.85 * (1.0 - min(s_prod * 1e20, 0.1))

results = [
    ("S-Hg-S Ligand", "Mol Weight", f"{mw:.2f} g/mol", f"{actual_efficiency*100:.2f}%"),
    ("S-Hg-S Ligand", "LogP", f"{logp:.2f}", f"{actual_efficiency*100:.2f}%"),
    ("Bio-Matrix", "Temp", f"{T_kelvin:.2f} K", f"{actual_efficiency*100:.2f}%"),
    ("Neural Net", "Spikes", f"{len(spikes.i)}", f"{actual_efficiency*100:.2f}%"),
    ("Neural Net", "Neurons", f"{N_total}", f"{actual_efficiency*100:.2f}%"),
    ("Thermodynamics", "Entropy", f"{s_prod:.2e}", f"{actual_efficiency*100:.2f}%")
]

print(f"{'Component':<20} | {'Metric':<12} | {'Value':<12} | {'Efficiency':<10}")
print("-" * 65)
for comp, met, val, eff in results:
    print(f"{comp:<20} | {met:<12} | {val:<12} | {eff:<10}")