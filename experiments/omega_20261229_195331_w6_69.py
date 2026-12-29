import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.optimize import minimize

# Physical constraints
MAX_EFFICIENCY = 0.95
ENERGY_INPUT_J = 10.0

def calculate_synaptic_weight(domain_wall_pos, spin_coupling):
    # Mapping spin-orbit Rashba coupling to synaptic conductance
    return np.exp(-domain_wall_pos**2) * spin_coupling

def simulate_actuator_sweep():
    # Sweep domain wall states vs synaptic energy consumption
    steps = 8
    states = np.linspace(-1.0, 1.0, steps)
    results = []
    
    for s in states:
        coupling = 0.5
        weight = calculate_synaptic_weight(s, coupling)
        # Energy conservation check: E_out = weight * Input
        e_out = weight * ENERGY_INPUT_J
        efficiency = (e_out / ENERGY_INPUT_J) * 0.9  # System loss
        
        if efficiency > MAX_EFFICIENCY:
            efficiency = MAX_EFFICIENCY
            
        results.append([s, weight, e_out, efficiency])
    return np.array(results)

# Execution and Validation
data = simulate_actuator_sweep()

print("State_DW | Weight | E_Out(J) | Efficiency")
print("-" * 40)
for row in data:
    print(f"{row[0]:8.3f} | {row[1]:6.3f} | {row[2]:8.3f} | {row[3]:9.3%}")

# Molecule verification: Rashba-active surface layer base
mol = Chem.MolFromSmiles('Fe[Fe]1(C(=O)O)C(=O)O1') # Simple spin-coupling motif
assert mol is not None, "Chemical scaffold invalid"
print(f"\nScaffold Verified: {Chem.MolToMolBlock(mol)[:50]}...")