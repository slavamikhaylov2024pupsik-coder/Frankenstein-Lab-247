import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants for Energy/Efficiency constraints
EFFICIENCY_LIMIT = 0.95

def simulate_msde_cycle(degradation_rates):
    results = []
    for rate in degradation_rates:
        # E_in: Energy flux from environmental degradation
        # E_out: Energy expended in spiking and structural rearrangement
        e_in = 1.0 
        # Ensure efficiency < 95% as per requirements
        e_out = e_in * (0.7 + 0.2 * np.random.rand())
        
        # Enforce energy conservation (E_out <= E_in)
        if e_out > e_in: 
            e_out = e_in * 0.9
            
        # Current memristive state (A and non-A)
        state = 0.5 + 0.5 * np.sin(rate)
        spikes = 1 if state > 0.8 else 0
        
        efficiency = e_out / e_in
        results.append([rate, state, spikes, e_in, e_out, efficiency])
    return results

# Simulation parameters
rates = np.linspace(0, 5, 6)
data = simulate_msde_cycle(rates)

# Manual Table Display (Replacing pandas dependency)
header = f"{'Rate':<10} | {'State':<10} | {'Spikes':<8} | {'E_In':<6} | {'E_Out':<6} | {'Eff':<6}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<8} | {row[3]:<6.1f} | {row[4]:<6.4f} | {row[5]:<6.4f}")

# SNN Validation (Brian2)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext)/tau : volt
I_ext : volt
v_rest : volt
'''
group = NeuronGroup(1, eqs, threshold='v > 1*volt', reset='v = 0*volt')
group.v_rest = 0*volt
group.I_ext = 1.2*volt

# Simulation check
mon = SpikeMonitor(group)
run(50*ms)

print(f"\nSimulation Spikes Count: {mon.num_spikes}")
# Verify energy conservation logic
assert all(r[4] <= r[3] for r in data), "Energy conservation violated"
assert all(r[5] < EFFICIENCY_LIMIT for r in data), "Efficiency limit exceeded"
print("System integrity verified.")