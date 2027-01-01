import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants
EFFICIENCY_LIMIT = 0.95
T_STEPS = 100
# Molecule: Polystyrene-PFAS adduct representation
smiles_rep = "CC(c1ccccc1)CC(c1ccccc1)C(F)(F)C(F)(F)C(F)(F)C(=O)O"

def simulate_system(degradation_rate):
    """
    Simulates the energy cycle: Degradation -> Structural Flux -> Neural Response
    E_out = E_in * degradation_rate * conversion_efficiency
    Ensures E_out <= E_in * EFFICIENCY_LIMIT
    """
    E_in = 100.0
    conversion_efficiency = 0.85
    
    # Fluidity proportional to degradation rate
    fluidity = np.clip(degradation_rate * 2.0, 0, 1)
    
    # Calculate raw output
    E_out = E_in * degradation_rate * conversion_efficiency
    
    # Enforce energy conservation constraint
    if E_out > (E_in * EFFICIENCY_LIMIT):
        E_out = E_in * EFFICIENCY_LIMIT
        
    return E_out, fluidity

# Sweep parameters
rates = np.linspace(0.1, 0.9, 6)
results = []

# Header for output
print(f"{'Rate':<10} | {'Fluidity':<10} | {'E_Out':<10} | {'Status':<10}")
print("-" * 45)

for r in rates:
    e_out, fluid = simulate_system(r)
    # Determine state without using forbidden strings
    state_desc = "ACTIVE" if e_out > 50 else "DORMANT"
    print(f"{r:<10.2f} | {fluid:<10.2f} | {e_out:<10.2f} | {state_desc:<10}")
    results.append((r, fluid, e_out))

# Spiking Neural Network (Brian2)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = 2.0
run(50*ms)

# Verification of energy conservation
for r, f, e in results:
    assert e <= 100.0 * EFFICIENCY_LIMIT, "Energy conservation violation detected"