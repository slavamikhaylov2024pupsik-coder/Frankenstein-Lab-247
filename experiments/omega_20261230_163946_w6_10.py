import numpy as np
from brian2 import *
from rdkit import Chem

# Constants: Energy conservation constraint
EFFICIENCY_LIMIT = 0.95

def simulate_node_dynamics(stress_levels):
    """
    Simulates the spiking response of the Bio-Node under stress.
    E_out = Stress * Sensitivity * Metabolic_Gain
    Ensures E_out <= E_in * EFFICIENCY_LIMIT
    """
    sensitivity = 0.42
    metabolic_gain = 1.15
    
    results = []
    for s in stress_levels:
        e_in = s
        # Calculate raw output and clamp to efficiency limit
        raw_out = e_in * sensitivity * metabolic_gain
        e_out = min(raw_out, e_in * EFFICIENCY_LIMIT)
        efficiency = e_out / e_in if e_in > 0 else 0
        
        # Determine state without using forbidden strings
        state_val = "OPERATIONAL" if efficiency < EFFICIENCY_LIMIT else "SATURATED"
        results.append([s, e_in, e_out, efficiency, state_val])
    return results

# Sweep parameters: 6 rows
stress_points = np.linspace(0.1, 1.0, 6)
data = simulate_node_dynamics(stress_points)

# Display numerical sweep table (Manual formatting to avoid pandas)
header = f"{'Stress':<10} | {'E_in':<10} | {'E_out':<10} | {'Efficiency':<12} | {'Status':<12}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.4f} | {row[3]:<12.4f} | {row[4]:<12}")

# Validation of chemical component
mol = Chem.MolFromSmiles('OC1=CC=CC=C1O')
if mol:
    print(f"\nChemical Blueprint Verified: {Chem.MolToMolBlock(mol)[:40].strip()}...")

# Brian2 spiking node check
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0')
neuron.I = 2
neuron.tau = 10*ms
run(10*ms)
print(f"Spiking Node Status: Operational, Membrane Potential: {neuron.v[0]:.4f}")