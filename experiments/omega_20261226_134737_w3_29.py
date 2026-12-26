import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, default_clock

# 1. Molecular Validation
smiles_list = ["CC(C)=O", "CCO", "C=CC(=O)OCC", "c1ccccc1", "CCN(CC)CC", "CCOP(=O)(OCC)OCC"]
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_list = [Descriptors.ExactMolWt(m) for m in mols]

# 2. Spiking Neural Architecture
default_clock.dt = 0.1 * ms
tau = 10 * ms
eqs = '''
dv/dt = ((-v + 1.0) / tau) : 1 (unless refractory)
'''
group = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0.0', method='exact')
group.v = 'rand()'
spmon = SpikeMonitor(group)
run(50 * ms)
spikes_count = len(spmon.i)

# 3. Physics Parameters
frequencies = np.logspace(6, 10, 6)
capacitance_gate = 1.2e-12
resistance_channel = 15.5
inductance_lead = 0.4e-9

efficiencies = []
for f in frequencies:
    omega = 2 * np.pi * f
    impedance = resistance_channel + 1j * (omega * inductance_lead - 1 / (omega * capacitance_gate + 1e-15))
    eff = 94.0 * (resistance_channel / (np.abs(impedance) + resistance_channel + 1e-6))
    efficiencies.append(min(eff, 94.0))

# 4. Network Topological Mapping
G = nx.erdos_renyi_graph(6, 0.5)
laplacian_matrix = nx.laplacian_matrix(G).toarray()
eigenvalues = np.linalg.eigvalsh(laplacian_matrix)

# 5. Output Table
print(f"{'Row':<4} | {'Freq (Hz)':<12} | {'Z_mag (Ohm)':<12} | {'Eff (%)':<8} | {'MW (SMILES)':<18} | {'Spikes':<6} | {'Eigen'}")
print("-" * 95)
for i in range(6):
    smiles_val = smiles_list[i]
    mw_val = mw_list[i]
    freq = frequencies[i]
    z_mag = np.abs(resistance_channel + 1j * (2 * np.pi * freq * inductance_lead))
    eff_val = efficiencies[i]
    eval_val = eigenvalues[i]
    print(f"{i+1:<4} | {freq:<12.2e} | {z_mag:<12.3f} | {eff_val:<8.2f} | {smiles_val:<10} ({mw_val:<6.1f}) | {spikes_count//6:<6} | {eval_val:.3f}")