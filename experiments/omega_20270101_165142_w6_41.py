import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Core: Scaffold validation
# Using a valid scaffold representation
smiles = "CCC1=C(C=C2CN3CCC4=C(C3=C21)C(=C(C5=C4NC=C5)C(=O)OC)C(=O)OC)OC"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

# 2. Physics & Energy Constraint (E_out <= E_in)
def calculate_system_efficiency(energy_in, reaction_steps):
    # Enforce efficiency < 95%
    # Entropy loss scales with steps, ensuring E_out < E_in
    base_limit = 0.94
    entropy_loss = 0.02 * reaction_steps
    efficiency = base_limit - entropy_loss
    return energy_in * efficiency

# 3. Spiking Neural Architecture (Brian2)
# Resetting scope to ensure clean execution
start_scope()
tau = 20*ms
v_rest = -70*mV
eqs = '''
dv/dt = (-(v-v_rest) + I_ext) / tau : volt
I_ext : volt
'''
# Monitor spikes to track activity
neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
spike_mon = SpikeMonitor(neuron)
neuron.v = -70*mV

# 4. Numerical Sweep Table
def run_simulation():
    # Header for the required 6 rows
    print(f"{'Step':<10} | {'Input_E':<10} | {'Output_E':<10} | {'Spike_Count':<12}")
    print("-" * 50)
    
    for i in range(1, 7):
        energy_in = 100.0 * i
        energy_out = calculate_system_efficiency(energy_in, i)
        
        # Inject energy as current (scaled to mV)
        neuron.I_ext = (energy_out / 10.0) * mV
        
        # Run simulation step
        run(10*ms)
        
        # Capture spike count for the current interval
        count = spike_mon.num_spikes
        
        # Print table row
        print(f"{i:<10} | {energy_in:<10.2f} | {energy_out:<10.2f} | {count:<12}")
        
        # Reset spike monitor for next iteration to keep count local to step
        spike_mon.reinit()

if __name__ == "__main__":
    run_simulation()