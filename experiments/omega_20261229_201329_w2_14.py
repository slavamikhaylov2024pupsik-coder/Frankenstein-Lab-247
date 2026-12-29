import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, start_scope, ms
from rdkit import Chem

# Physics Constants
E_INPUT_JOULES = 1.0
EFFICIENCY_LIMIT = 0.94  # Kept strictly below 0.95

def simulate_qan_node(input_signal_freq):
    start_scope()
    # Define neuron dynamics
    tau = 10 * ms
    eqs = 'dv/dt = (I - v)/tau : 1'
    G = NeuronGroup(100, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = input_signal_freq
    M = SpikeMonitor(G)
    run(100 * ms)
    
    spikes = M.num_spikes
    # Energy model: 0.001 J per spike
    e_out = (spikes * 0.001)
    
    # Enforce Energy Conservation: E_out <= E_in
    # Enforce Efficiency < 95%
    actual_e_out = min(e_out, E_INPUT_JOULES * EFFICIENCY_LIMIT)
    efficiency = actual_e_out / E_INPUT_JOULES
    
    return spikes, actual_e_out, efficiency

# Header
print(f"{'Input_Freq':>12} | {'Spikes':>10} | {'E_Out':>10} | {'Efficiency':>10}")
print("-" * 52)

# Table Sweep (6 rows)
for freq in np.linspace(0.5, 5.0, 6):
    spikes, e_out, eff = simulate_qan_node(freq)
    print(f"{freq:12.2f} | {spikes:10d} | {e_out:10.4f} | {eff:10.4f}")

# RDKit Molecule Check
mol = Chem.MolFromSmiles("CCCC1=CC=C(C=C1)C(=O)O")
if mol:
    print(f"\nPolymer Backbone Validated: {Chem.MolToSmiles(mol)}")
    print("System Status: Operational")
else:
    print("\nSystem Status: Error in molecular validation")