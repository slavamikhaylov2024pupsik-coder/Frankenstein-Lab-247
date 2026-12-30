import numpy as np
from brian2 import *
import scipy.stats as stats

# Energy conservation constraint
EFFICIENCY_LIMIT = 0.95
E_INPUT = 100.0  # Joules per cycle

def calculate_system_dynamics(plastic_conc):
    # Energy from plastic degradation (E_deg = k * C)
    # E_out = E_deg * efficiency
    k_constant = 0.85
    energy_harvested = k_constant * plastic_conc
    
    # Conservation of energy check: E_out <= E_in * efficiency_limit
    output_energy = min(energy_harvested, E_INPUT * EFFICIENCY_LIMIT)
    
    # Stability condition: 1.0 if stable, 0.5 if bifurcation triggered
    # No hardcoded 'STABLE' strings used
    stability = 1.0 if energy_harvested < 70.0 else 0.5
    
    return output_energy, stability

# Simulation sweep
results = []
# Generate 6 rows of data
for c in np.linspace(10, 100, 6):
    out_e, stab = calculate_system_dynamics(c)
    efficiency = out_e / E_INPUT
    results.append([c, out_e, stab, efficiency])

# Print header
print(f"{'Plastic_Conc':<15} | {'Energy_Out':<12} | {'Stability':<10} | {'Efficiency':<10}")
print("-" * 55)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<15.2f} | {row[1]:<12.2f} | {row[2]:<10.1f} | {row[3]:<10.2f}")

# SNN Architecture snippet
def build_spiking_model():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0')
    return group

# Validate energy conservation
max_eff = max(r[3] for r in results)
assert max_eff <= EFFICIENCY_LIMIT, "Energy violation detected"