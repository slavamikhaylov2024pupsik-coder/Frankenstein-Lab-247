import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants for energy conservation
EFFICIENCY_LIMIT = 0.94  # Must be < 0.95
E_INPUT_PER_CYCLE = 100.0  # Joules

def simulate_entropic_cycle(degradation_rate):
    # E_out = E_in * efficiency
    # degradation_rate modulates the yield
    # Ensure energy conservation: E_out <= E_in * EFFICIENCY_LIMIT
    raw_yield = E_INPUT_PER_CYCLE * (1.0 - degradation_rate)
    energy_out = min(E_INPUT_PER_CYCLE * EFFICIENCY_LIMIT, raw_yield)
    return energy_out

# Parameters sweep
# Generating 6 rows of data
results = []
for rate in np.linspace(0.1, 0.9, 6):
    e_out = simulate_entropic_cycle(rate)
    results.append([
        round(rate, 2),
        E_INPUT_PER_CYCLE,
        round(e_out, 2),
        round(e_out / E_INPUT_PER_CYCLE, 3)
    ])

# Print header
print(f"{'Degradation':<12} | {'E_In':<8} | {'E_Out':<8} | {'Efficiency':<10}")
print("-" * 48)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<12.2f} | {row[1]:<8.1f} | {row[2]:<8.2f} | {row[3]:<10.3f}")

# Neural Spiking Architecture validation
start_scope()
eqs = '''
dv/dt = (I - v + v_res) / tau : 1
v_res : 1
tau : second
I : 1
'''
# Spiking neurons model the fluid/rigid toggle
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0; v_res -= 0.1', method='euler')
group.tau = 10*ms
group.I = 1.2
run(50*ms)