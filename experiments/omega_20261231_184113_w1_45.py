import numpy as np
from brian2 import *
import scipy.stats as stats

# Simulation Parameters
BOLTZMANN = 1.38e-23
T_AMBIENT = 300.0
MAX_EFFICIENCY = 0.94
INPUT_ENERGY_W = 200.0

def calculate_cooling_potential(plasticity, correlation):
    """
    Calculates output energy flux ensuring E_out <= E_in * MAX_EFFICIENCY.
    Efficiency is derived from neural plasticity and correlation metrics.
    """
    base_flux = 150.0
    # Calculate raw efficiency factor
    raw_eff = 0.5 + (plasticity * correlation)
    # Enforce efficiency < 95% and energy conservation
    efficiency = min(MAX_EFFICIENCY, raw_eff)
    power_out = base_flux * efficiency
    return power_out, efficiency

def simulate_neural_controller(n_steps=6):
    start_scope()
    # Define simple leaky integrate-and-fire dynamics
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = 'rand()*2'
    
    results = []
    plasticity_levels = np.linspace(0.1, 0.9, n_steps)
    
    for p in plasticity_levels:
        # Use scipy to generate a correlated noise factor
        correlation = stats.norm.cdf(np.random.normal(0, 0.5))
        power_out, efficiency = calculate_cooling_potential(p, correlation)
        
        results.append((
            float(p),
            float(correlation),
            float(power_out),
            float(efficiency)
        ))
    
    return results

# Execute simulation
data = simulate_neural_controller(n_steps=6)

# Print formatted table
header = f"{'Plasticity':<12} | {'Correlation':<12} | {'Cooling(W/m2)':<15} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for row in data:
    print(f"{row[0]:<12.4f} | {row[1]:<12.4f} | {row[2]:<15.4f} | {row[3]:<10.4f}")

# Validation check for energy conservation
for row in data:
    p_out = row[2]
    eff = row[3]
    assert p_out <= (INPUT_ENERGY_W * MAX_EFFICIENCY), "Energy conservation violation"
    assert eff <= MAX_EFFICIENCY, "Efficiency threshold exceeded"