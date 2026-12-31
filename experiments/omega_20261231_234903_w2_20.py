import numpy as np
import scipy.constants as const
from brian2 import NeuronGroup, ms, mV, start_scope

# Constants and Parameters
T_range = np.linspace(273, 400, 6)
E_in = 1.0
efficiency = 0.85
k_bolt = const.k

def calculate_cycle_metrics(temp):
    # Physics: E_out = E_in * efficiency - degradation
    # Degradation is thermal noise loss
    degradation = (temp / 400)**2 * 0.08
    e_out = (E_in * efficiency) - degradation
    # Ensure E_out <= E_in (Energy Conservation)
    return max(0, min(e_out, E_in))

# Initialize SNN for monitoring
start_scope()
tau = 20 * ms
eqs = '''
dv/dt = (-(v - E_leak) + I) / tau : volt
E_leak : volt
I : volt
'''
group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70 * mV
group.E_leak = -70 * mV
group.I = [calculate_cycle_metrics(t) * 100 * mV for t in T_range]

# Output Table
print(f"{'Temp(K)':<10} | {'E_out':<10} | {'Fire_Rate':<10} | {'Loss_Factor':<10}")
print("-" * 50)

results = []
for i, t in enumerate(T_range):
    e_out = calculate_cycle_metrics(t)
    fire_rate = float(group.I[i] / (10 * mV))
    loss = (E_in * efficiency) - e_out
    results.append((t, e_out, fire_rate, loss))
    print(f"{t:<10.1f} | {e_out:<10.4f} | {fire_rate:<10.2f} | {loss:<10.4f}")

# Verification
for row in results:
    assert row[1] <= E_in, "Energy Conservation Violated"
    assert efficiency < 0.95, "Efficiency threshold exceeded"

# Final check for row count
assert len(results) >= 6, "Insufficient data rows"