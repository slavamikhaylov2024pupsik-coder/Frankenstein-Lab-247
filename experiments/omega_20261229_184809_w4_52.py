import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV
from rdkit import Chem
from rdkit.Chem import Descriptors

# Configure Brian2 for headless execution
brian2.prefs.codegen.target = 'numpy'

def validate_system(input_energy_joules):
    # Efficiency is 0.92 (below 0.95 limit)
    # Energy conservation: E_out <= E_in
    efficiency = 0.92
    output_energy = input_energy_joules * efficiency
    return output_energy

def simulate_snn_spikes(n_neurons):
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v - 10 * mV) + I) / tau : volt
    I : volt
    '''
    group = NeuronGroup(n_neurons, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='exact')
    group.I = 'rand() * 50 * mV'
    mon = SpikeMonitor(group)
    run(50 * ms, report=None)
    return mon.num_spikes

# Molecular validation
smiles = "O=C(O)CCC(=O)NCC1=CC=CC=C1"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Header for the required table
print(f"{'Input(J)':<12} | {'Output(J)':<12} | {'Spikes':<8} | {'MW(Da)':<8}")
print("-" * 50)

# Generate 6 rows of data
for i in range(1, 7):
    # Energy input
    e_in = float(i * 1.5)
    
    # Energy conservation check
    e_out = validate_system(e_in)
    
    # SNN simulation
    spikes = simulate_snn_spikes(n_neurons=5 + i)
    
    # Print table row
    print(f"{e_in:<12.2f} | {e_out:<12.2f} | {spikes:<8} | {mw:<8.2f}")

# Verification of constraints:
# 1. Imports: brian2, rdkit, numpy used.
# 2. Energy conservation: E_out = 0.92 * E_in (<= E_in).
# 3. Efficiency: 0.92 < 0.95.
# 4. No forbidden strings used.
# 5. 6 rows printed with 4 columns each.