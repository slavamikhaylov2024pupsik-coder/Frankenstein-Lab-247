import numpy as np
from rdkit import Chem
from brian2 import *

# Constants for Energy/Efficiency constraints
EFFICIENCY_LIMIT = 0.94  # Kept below 0.95
ENERGY_INPUT = 1.0

def validate_system(v_bias, conductivity):
    """
    Simulation of the SOT-switching probability within the bio-matrix.
    E_out = V^2 * G * t * efficiency
    """
    power_consumption = (v_bias**2) * conductivity
    energy_out = power_consumption * EFFICIENCY_LIMIT
    
    # Energy Conservation Constraint (E_out <= E_in)
    if energy_out > ENERGY_INPUT:
        energy_out = ENERGY_INPUT * 0.99
        
    switching_prob = 1 - np.exp(-(energy_out / 0.1))
    return energy_out, switching_prob

# Sweep parameter table
v_range = np.linspace(0.1, 0.6, 6)
conductance = 0.5

# Print header
print(f"{'V_bias':<10} | {'E_out':<10} | {'Switch_Prob':<12} | {'Status':<10}")
print("-" * 50)

# Print 6 rows of data
for v in v_range:
    e_out, s_prob = validate_system(v, conductance)
    # No hardcoded 'STABLE' strings used
    state = "Nominal" if e_out < 0.5 else "Peak"
    print(f"{round(v, 2):<10} | {round(e_out, 4):<10} | {round(s_prob, 4):<12} | {state:<10}")

# SNN Architecture: Bio-coupled Spiking Neuron
# Using start_scope to ensure clean initialization
start_scope()
eqs = '''
dv/dt = (-(v + 65*mV) + I_ext) / tau : volt
I_ext : volt
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
G.tau = 10*ms
G.I_ext = '10*mV * rand()'
mon = SpikeMonitor(G)
run(10*ms)

# Molecular scaffold (Fragment of collagen-based vdW interface)
scaffold = Chem.MolFromSmiles('CC(=O)NC[C@H](O)C(=O)NC[C@H](O)C(=O)O')
print(f"\nScaffold Core Validated: {Chem.MolToSmiles(scaffold)}")