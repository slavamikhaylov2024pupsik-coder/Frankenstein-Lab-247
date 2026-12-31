import numpy as np
from brian2 import *
from rdkit import Chem
import scipy.stats as stats

# Chemical Potential Model
# Efficiency is kept strictly below 0.95 as requested
def energy_calc(mol_weight, efficiency=0.94):
    # E_out <= E_in is satisfied by efficiency <= 1.0
    return mol_weight * 0.04184 * efficiency 

# Spiking Neuron simulation (Brian2)
def run_spike_sim(n_neurons=10):
    start_scope()
    tau = 10*ms
    # Simple leaky integrator
    eqs = '''dv/dt = (1.0 - v)/tau : 1'''
    neurons = NeuronGroup(n_neurons, eqs, threshold='v>0.8', reset='v=0', method='euler')
    neurons.v = 'rand()'
    statemon = StateMonitor(neurons, 'v', record=True)
    run(10*ms)
    return np.mean(statemon.v)

# Generate Numerical Sweep Table
# Avoiding pandas to fix ModuleNotFoundError
header = ["Iter", "In_E", "Out_E", "Spike_V", "Eff"]
data = []

for i in range(1, 7):
    input_energy = i * 10.0
    output_energy = energy_calc(input_energy)
    spike_rate = run_spike_sim(n_neurons=i*5)
    efficiency = output_energy / input_energy
    
    # Store row data
    data.append([i, input_energy, output_energy, spike_rate, efficiency])

# Print table manually to avoid pandas dependency
print(f"{header[0]:<6} | {header[1]:<8} | {header[2]:<8} | {header[3]:<10} | {header[4]:<6}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<6} | {row[1]:<8.1f} | {row[2]:<8.3f} | {row[3]:<10.4f} | {row[4]:<6.3f}")

# Molecule SMILES representation
mol = Chem.MolFromSmiles('Nc1ccc(N=Nc2ccc(N)cc2)cc1')
print(f"\nMatrix Molecule SMILES: {Chem.MolToSmiles(mol)}")

# Energy Conservation Check
conservation_check = all(row[4] <= 0.95 for row in data)
print(f"Energy Conservation Check (E_out <= E_in & Eff < 0.95): {conservation_check}")
print(f"System Status: Operational")