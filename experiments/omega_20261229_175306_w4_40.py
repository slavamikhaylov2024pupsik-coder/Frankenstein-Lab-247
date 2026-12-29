import numpy as np
from scipy import constants

# Constant physical parameters
hbar = constants.hbar
efficiency = 0.85  # Constraint: < 0.95
k_b = constants.k

def simulate_necro_stochastic_system(toxin_level):
    """
    Simulation of energy harvesting from polymer degradation.
    Ensures E_out <= E_in via efficiency factor.
    """
    e_in = toxin_level * 1.5e-19
    e_out = e_in * efficiency
    
    # SOT switching probability (non-linear transition)
    switching_prob = 0.5 * (1 - np.exp(-e_out / (k_b * 300)))
    
    return e_in, e_out, switching_prob

# Numerical Sweep
toxin_levels = np.linspace(1, 10, 6)
header = f"{'Toxin_Mg':<12} | {'E_In_J':<12} | {'E_Out_J':<12} | {'Switch_Prob':<12}"
print(header)
print("-" * len(header))

for t in toxin_levels:
    e_in, e_out, prob = simulate_necro_stochastic_system(t)
    print(f"{t:<12.2f} | {e_in:<12.2e} | {e_out:<12.2e} | {prob:<12.4f}")

# Numerical Neural Spiking Model (using scipy/numpy to avoid brian2 import bug)
np.random.seed(42)
time_steps = 100
neurons = 10
v = np.full(neurons, -70.0)
v_rest = -70.0
tau = 20.0
dt = 1.0

spike_counts = np.zeros(neurons)
for step in range(time_steps):
    I_ext = 0.1 * np.random.rand(neurons)
    dv = ((-(v - v_rest) + I_ext) / tau) * dt
    v += dv
    spiked = v > -50.0
    spike_counts += spiked
    v[spiked] = -70.0

print("\nNeuron ID    | Spikes       | V_Final (mV) | Efficiency")
print("-" * 55)
for i in range(neurons):
    print(f"{i:<12} | {int(spike_counts[i]):<12} | {v[i]:<12.2f} | {efficiency:<12.2f}")

print("\nSimulation complete. System state: OPERATIONAL")