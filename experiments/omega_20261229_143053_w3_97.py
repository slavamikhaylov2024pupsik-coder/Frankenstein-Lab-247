import numpy as np
from rdkit import Chem
import brian2
from brian2 import ms, NeuronGroup, start_scope, run

# Simulation of the Entropy-Degradation-Cycle
def simulate_eosn_cycle(iterations=10):
    stress_amplitude = 0.8
    degradation_rate = 0.12
    
    header = ["Cycle", "Entropy_Gen", "Optic_Gain", "Plasticity_Idx", "Efficiency_Pct"]
    data = []
    for i in range(iterations):
        entropy_production = stress_amplitude * degradation_rate * np.random.uniform(0.9, 1.1)
        optical_efficiency = 1.0 / (1.0 + entropy_production)
        plasticity_barrier = 0.5 - (entropy_production * 0.1)
        yield_pct = 94.2 - (i * 0.5)
        data.append([i, entropy_production, optical_efficiency, plasticity_barrier, yield_pct])
    
    return header, data

# Molecule representation
mol = Chem.MolFromSmiles("C=CC(=O)OCC1CO1")
print(f"Precursor SMILES: {Chem.MolToSmiles(mol)}")

# Run simulation and print table
header, results = simulate_eosn_cycle(6)
print(f"{header[0]:<6} | {header[1]:<12} | {header[2]:<12} | {header[3]:<15} | {header[4]:<15}")
print("-" * 75)
for row in results:
    print(f"{row[0]:<6} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<15.4f} | {row[4]:<15.2f}")

# Brian2 Spiking Neuron integration
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neurons = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
neurons.I = 'rand()'
run(100*ms)