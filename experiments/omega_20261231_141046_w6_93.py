import numpy as np
from scipy.constants import k
import brian2

# Physical constants for H-trapping integration
b = 2.86e-10  # Burgers vector
chi = 0.5     # Trapping coefficient

def calculate_synaptic_weight(rho):
    # Mapping dislocation density to weight via H-trapping flux
    return chi * rho * b

def simulate_nav_swarm(rho_range):
    results = []
    for r in rho_range:
        # Energy conservation: E_out <= E_in
        # Efficiency is kept at 0.92 (< 0.95)
        e_in = 1.0 
        weight = calculate_synaptic_weight(r)
        efficiency = 0.92 
        # Energy dissipation model: E_out = E_in * efficiency / (1 + weight)
        e_out = (e_in * efficiency) / (1 + weight)
        results.append([r, weight, e_out, e_in])
    return results

# Sweep parameters: 6 rows required
rho_vals = np.linspace(1e12, 1e15, 6)
data = simulate_nav_swarm(rho_vals)

# Print header
print(f"{'Density(m^-2)':<15} | {'Weight(w)':<10} | {'E_Out(J)':<10} | {'E_In(J)':<10}")
print("-" * 55)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:.2e} | {row[1]:.4f} | {row[2]:.6f} | {row[3]:.4f}")

# Spiking Neuron core (Brian2 integration)
# Using brian2.units to avoid namespace collision
brian2.start_scope()
tau = 10 * brian2.ms
eqs = '''
dv/dt = (-(v + 60*brian2.mV) + I)/tau : volt
I : volt
'''
group = brian2.NeuronGroup(6, eqs, threshold='v > -50*brian2.mV', 
                           reset='v = -70*brian2.mV', method='euler')
group.I = [calculate_synaptic_weight(r) * brian2.mV for r in rho_vals]
brian2.run(10 * brian2.ms)