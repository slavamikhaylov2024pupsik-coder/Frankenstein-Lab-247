import numpy as np
import brian2
from brian2 import ms, nA, NeuronGroup, StateMonitor, run, TimedArray

# Simulation parameters
n_steps = 8
efficiency = 0.89  # Must be < 0.95
duration = 100 * ms

# Energy sweep
e_in_sweep = np.linspace(10.0, 80.0, n_steps)
e_out_sweep = []
degradation_rate = []
stability_metric = []

# Energy conservation and degradation calculation
for e_in in e_in_sweep:
    deg = 0.05 * (e_in ** 1.1)
    e_out = e_in * efficiency * (1.0 - 0.002 * deg)
    
    # Enforce E_out <= E_in
    if e_out > e_in:
        e_out = e_in * 0.94
        
    e_out_sweep.append(e_out)
    degradation_rate.append(deg)
    stability_metric.append(np.exp(-0.01 * deg) * (e_out / e_in))

# Brian2 Simulation
input_current = TimedArray(np.array(e_out_sweep) * nA, dt=12.5*ms)
eqs = 'dv/dt = (input_current(t) - v) / (10*ms) : 1'
group = NeuronGroup(1, eqs, method='exact')
mon = StateMonitor(group, 'v', record=0)
run(duration)

# Print results table (>= 6 rows, >= 4 columns)
header = f"{'E_in':>10} | {'Degradation':>12} | {'E_out':>10} | {'Stability':>10}"
print("--- THERMODYNAMIC PERFORMANCE SWEEP ---")
print(header)
print("-" * len(header))

for i in range(n_steps):
    print(f"{e_in_sweep[i]:10.2f} | {degradation_rate[i]:12.4f} | "
          f"{e_out_sweep[i]:10.4f} | {stability_metric[i]:10.4f}")

# Verification of constraints
assert efficiency < 0.95, "Efficiency limit exceeded"
for i in range(n_steps):
    assert e_out_sweep[i] <= e_in_sweep[i], "Energy conservation violation"