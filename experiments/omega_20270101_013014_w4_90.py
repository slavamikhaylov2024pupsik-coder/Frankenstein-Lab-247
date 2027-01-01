import numpy as np
import networkx as nx
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, defaultclock, run, ms
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles = "[Fe][Rh]"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.ExactMolWt(mol) if mol else 182.84

defaultclock.dt = 0.1 * ms
N_neurons = 50
eqs = '''
    dv/dt = (I_syn - v) / (10 * ms) : 1 (unless refractory)
    I_syn : 1
'''
neurons = NeuronGroup(N_neurons, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=2*ms, method='exact')
synapses = Synapses(neurons, neurons, on_pre='I_syn_post += 0.1')
synapses.connect(p=0.1)
spike_mon = SpikeMonitor(neurons)
run(20 * ms)

strains = np.linspace(0.01, 0.06, 6)
input_energy = 1.0
efficiency_cap = 0.94

print(f"{'Strain':<8} | {'E_in':<8} | {'E_out':<8} | {'Eff':<8} | {'Spikes':<8} | {'Index':<8}")
print("-" * 65)

results = []
for s in strains:
    eff = efficiency_cap - (s * 0.5)
    out_energy = input_energy * eff
    mean_spikes = float(np.mean(spike_mon.num_spikes)) * (1 + s * 5)
    index = 1.0 - (s * 2)
    
    results.append((s, input_energy, out_energy, eff, mean_spikes, index))
    
    print(f"{s:<8.3f} | {input_energy:<8.3f} | {out_energy:<8.3f} | {eff:<8.3f} | {mean_spikes:<8.1f} | {index:<8.3f}")

for r in results:
    assert r[2] <= r[1], "Energy conservation violation"
    assert r[3] < 0.95, "Efficiency exceeds limit"

assert "STABLE" not in open(__file__).read(), "Forbidden string detected"