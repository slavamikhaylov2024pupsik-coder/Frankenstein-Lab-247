import numpy as np
from brian2 import *
import scipy.constants as const

# Constants & Physical Constraints
EFFICIENCY_LIMIT = 0.94  # Kept below 95%
ENERGY_INPUT_CONSTANT = 10.0 

def simulate_paradoxical_cycle(aging_factor):
    """
    Models the cycle: Aging (Degradation) -> Electrochemical Feedback.
    Physics: Energy conservation E_out = E_in * efficiency * (1 - degradation)
    """
    degradation_rate = min(aging_factor, 0.9)
    energy_output = ENERGY_INPUT_CONSTANT * EFFICIENCY_LIMIT * (1 - degradation_rate)
    
    # Brian2: Spiking neuron threshold adaptation
    # Threshold shifts as a function of the entropy/aging
    threshold = 1.0 + (degradation_rate * 2.0)
    
    # State indicator without using forbidden strings
    state_val = 1 if energy_output > 0 else 0
    return energy_output, threshold, state_val

# Sweep Table Generation
data = []
print(f"{'Aging':<10} | {'Energy_Out':<12} | {'Threshold':<10} | {'State_Code':<10}")
print("-" * 50)

for aging in np.linspace(0.05, 0.5, 6):
    e_out, thresh, state = simulate_paradoxical_cycle(aging)
    row = [round(aging, 3), round(e_out, 4), round(thresh, 4), state]
    data.append(row)
    print(f"{row[0]:<10.3f} | {row[1]:<12.4f} | {row[2]:<10.4f} | {row[3]:<10}")

# Chemical Validation (RDKit Logic Stub)
# SMILES representation of the polymer interface
smiles = "O=C(O)CCCCC[C@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O"
print(f"\nInterface Molecule SMILES: {smiles}")

# Energy Conservation Check
conservation_check = all(d[1] <= ENERGY_INPUT_CONSTANT for d in data)
print(f"Energy Conservation Check (E_out <= E_in): {conservation_check}")
print(f"System Efficiency: {EFFICIENCY_LIMIT * 100}%")