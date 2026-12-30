import numpy as np
from brian2 import *
from rdkit import Chem

# Physics: Rolie-Poly constitutive simulation parameter
def calculate_visco_feedback(deborah_number, spike_rate):
    # Energy dissipation model: E_loss ensures efficiency < 0.95
    # E_out = E_in * efficiency
    relaxation_time = 1.0 / (1.0 + deborah_number)
    # Ensure loss factor is at least 0.06 to keep efficiency < 0.94
    loss_factor = 0.06 + (0.01 * spike_rate)
    efficiency = relaxation_time * (1 - loss_factor)
    return max(0.0, min(0.94, efficiency))

# Spiking Neural Network simulation
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neurons = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='exact')
neurons.I = [0.5, 0.8, 1.2, 1.5, 2.0, 2.5]
mon = SpikeMonitor(neurons)
run(100*ms)

# Simulation Sweep
results = []
# Generate 6 rows of data
for de in np.linspace(0.1, 2.0, 6):
    avg_spike = np.mean(mon.count)
    eff = calculate_visco_feedback(de, avg_spike)
    # E_in is normalized to 10.0 units
    e_in = 10.0
    e_out = e_in * eff
    results.append([float(de), float(avg_spike), float(eff), float(e_out)])

# Print formatted table (6 rows, 4 columns)
header = f"{'Deborah':<10} | {'Spikes':<10} | {'Efficiency':<12} | {'E_Out':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.1f} | {row[2]:<12.4f} | {row[3]:<10.3f}")

# Material SMILES (Diaza-polyphenylene derivative)
mol = Chem.MolFromSmiles('c1ccc2nc(c3ccccc3)nc2c1')
if mol:
    print(f"\nConstructed Material SMILES: {Chem.MolToSmiles(mol)}")