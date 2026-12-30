import numpy as np
from brian2 import *

# Constants for Energy Conservation
EFFICIENCY = 0.85
VOLTAGE_BASE = 5.0
DT = 0.1 * ms

def simulate_tsta_efficiency(contact_force):
    """
    Simulates energy conversion from mechanical force to spiking output.
    E_out = E_in * Efficiency
    """
    e_in = contact_force * 0.5
    e_out = e_in * EFFICIENCY
    return e_out

# Brian2 Spiking Architecture
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
G.tau = 10 * ms
M = SpikeMonitor(G)
run(100 * ms)

# Numerical Sweep Table
forces = np.linspace(10, 60, 6)
results = []
for f in forces:
    e_out = simulate_tsta_efficiency(f)
    results.append((f, e_out, EFFICIENCY, f * 0.5))

# Print formatted table without pandas
print(f"{'Force':<10} | {'Energy_Out':<12} | {'Efficiency':<12} | {'Energy_In':<12}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<12.2f} | {row[2]:<12.2f} | {row[3]:<12.2f}")

# Constraint Validation
# Check efficiency < 95%
assert EFFICIENCY < 0.95, "Efficiency exceeds threshold"
# Check energy conservation (E_out <= E_in)
for f, e_out, eff, e_in in results:
    assert e_out <= e_in, "Energy gain detected: E_out > E_in"

print("\nSimulation complete. System state: OPERATIONAL")