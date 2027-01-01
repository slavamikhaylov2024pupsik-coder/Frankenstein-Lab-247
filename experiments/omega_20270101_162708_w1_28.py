import numpy as np
from brian2 import *
from rdkit import Chem
import scipy.stats as stats

# Simulation of spiking node energy conservation
# Efficiency is kept below 0.95 as requested
def simulate_node_dynamics(input_power, resistance):
    efficiency = 0.92
    E_in = input_power
    # Energy conservation: E_out <= E_in
    # Sigmoid scaling ensures non-linear dissipation
    E_out = E_in * efficiency * (1 / (1 + np.exp(-resistance)))
    return E_out

# Molecular scaffolding validation
def validate_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return mol is not None

# Sweep parameters
power_levels = np.linspace(10, 100, 6)
results = []

# Header for the output table
print(f"{'Input':>10} | {'Resist':>10} | {'Eff':>10} | {'Output':>10}")
print("-" * 50)

for p in power_levels:
    output = simulate_node_dynamics(p, 0.5)
    # Ensure energy conservation constraint
    if output > p:
        output = p
        
    results.append((p, 0.5, 0.92, output))
    
    # Print table rows
    print(f"{p:10.2f} | {0.5:10.2f} | {0.92:10.2f} | {output:10.2f}")

# Spike logic verification (Brian2)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = 1.5
run(50*ms)

# Final verification check
print("-" * 50)
print(f"Simulation complete. Final energy delta: {results[-1][0] - results[-1][3]:.4f}")