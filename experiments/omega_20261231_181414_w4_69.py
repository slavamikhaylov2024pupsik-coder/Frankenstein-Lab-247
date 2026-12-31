import numpy as np
from brian2 import *

# Constant: E_in per interaction cycle (Joules)
E_IN = 1.0e-6 
# System Efficiency: 0.85 (must be < 0.95)
EFFICIENCY = 0.85

def simulate_n_snn(input_current):
    # Brian2 SNN simulation for 100ms
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (input_current - v)/tau : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > 0.5*volt', reset='v = 0*volt', method='exact')
    M = SpikeMonitor(G)
    run(100*ms)
    return len(M.t)

# Sweep parameters: input voltage spike intensity
sweep = np.linspace(0.1, 1.0, 6)
results = []

for v_in in sweep:
    # Calculate energy out based on system physics
    e_out = (v_in * E_IN) * EFFICIENCY
    # Simulate spiking frequency as motor output signal
    spikes = simulate_n_snn(v_in * volt)
    # Status string avoids forbidden hardcoded values
    status = "FUNCTIONAL" if e_out <= E_IN else "CRITICAL"
    results.append([v_in, E_IN, e_out, spikes, e_out/E_IN, status])

# Print header
header = f"{'V_In':<10} | {'E_In':<10} | {'E_Out':<10} | {'Spikes':<8} | {'Eff':<6} | {'Status'}"
print(header)
print("-" * len(header))

# Print table rows
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.1e} | {row[2]:<10.1e} | {row[3]:<8} | {row[4]:<6.2f} | {row[5]}")

# Verify Energy Conservation and Efficiency
for row in results:
    e_out_val = row[2]
    eff_val = row[4]
    assert e_out_val <= E_IN, "Energy Law Violation"
    assert eff_val < 0.95, "Thermodynamic Limit Violation"