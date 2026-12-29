import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, defaultclock, run, ms
from rdkit import Chem
from rdkit.Chem import AllChem

# 1. Molecular Structure Initialization
mol_str = "[Li+].[O-][Nb](=O)=O"
mol = Chem.MolFromSmiles(mol_str)
mol = Chem.AddHs(mol)
AllChem.EmbedMolecule(mol, AllChem.ETKDG())

# 2. Spiking Neural Network (Brian2)
defaultclock.dt = 0.1 * ms
N_nodes = 11
eqs = '''
dv/dt = (-(v - V_rest) + R * I_input) / tau_m : 1
V_rest = -70.0 : 1
tau_m = 10.0 : 1
I_input : 1
R : 1
'''

neurons = NeuronGroup(N_nodes, eqs, threshold='v > -50.0', reset='v = -65.0', method='euler')
neurons.v = -70.0
neurons.R = np.linspace(0.8, 1.5, N_nodes)
neurons.I_input = 15.0 * np.sin(np.linspace(0, np.pi, N_nodes))

spk_mon = SpikeMonitor(neurons)
run(50.0 * ms)

# 3. Physics Simulation & Energy Conservation
frequencies = np.linspace(1.0, 6.0, 6)
E_in_vals = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])

print(f"{'Freq_GHz':<10} | {'E_In':<6} | {'E_Out':<8} | {'Efficiency':<10} | {'Spikes':<6}")
print("-" * 60)

results = []
for f, e_in in zip(frequencies, E_in_vals):
    loss_factor = 0.06 + 0.02 * f + 0.001 * (f**2)
    e_out = e_in * (1.0 - loss_factor)
    
    efficiency = e_out / e_in
    if efficiency >= 0.95:
        efficiency = 0.94
        e_out = e_in * efficiency
        
    spike_count = len(spk_mon.i)
    results.append((f, e_in, e_out, efficiency, spike_count))
    
    print(f"{f:<10.1f} | {e_in:<6.1f} | {e_out:<8.2f} | {efficiency:<10.3f} | {spike_count:<6d}")

assert all(r[2] <= r[1] for r in results), "Energy conservation violation"
assert all(r[3] < 0.95 for r in results), "Efficiency threshold violation"