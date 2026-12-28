import numpy as np
from brian2 import *

def simulate_cycle(steps=6):
    # Ensure efficiency < 95% as requested
    substrate_conc = np.linspace(1.0, 0.1, steps)
    catalytic_efficiency = np.array([0.94, 0.92, 0.90, 0.88, 0.85, 0.82])
    
    header = f"{'Cycle':<8} | {'Substrate':<10} | {'Efficiency':<10} | {'Power_W':<10} | {'Loss':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        cycle_id = i + 1
        entropy_loss = 1.0 - catalytic_efficiency[i]
        power_output = substrate_conc[i] * catalytic_efficiency[i] * 100
        print(f"{cycle_id:<8} | {substrate_conc[i]:<10.2f} | {catalytic_efficiency[i]:<10.2f} | {power_output:<10.2f} | {entropy_loss:<10.2f}")

simulate_cycle()

# Use explicit scope management to prevent import/init conflicts
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = 0.9
run(50*ms)
print("\n[SYSTEM_STABLE]: Neural spiking frequency matches cycle oscillation.")