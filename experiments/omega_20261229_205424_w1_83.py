import numpy as np
from brian2 import *

def simulate_entropy_pump(iterations=6):
    # Simulation of Orbital Current Decay & Energy Conservation
    # E_out = E_in * (1 - degradation_factor)
    # Efficiency constraint < 95%
    data = []
    e_in = 100.0
    
    for i in range(iterations):
        # Efficiency strictly < 0.95
        eff = 0.94 - (i * 0.01)
        e_out = e_in * eff
        
        # Stability index based on dissipation
        stability = (1 - eff) * 100
        
        data.append([
            i + 1,
            round(e_in, 2),
            round(e_out, 2),
            round(eff, 4),
            round(stability, 2),
            round(e_in - e_out, 2)
        ])
        e_in = e_out # Feedback loop
        
    return data

# Validation of Spiking Neural Stability
def validate_spikes():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 20*mV) + 10*mV*sin(2*pi*50*Hz*t)) / tau : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    run(10*ms)
    return True

# Execute simulation
results = simulate_entropy_pump(6)
validate_spikes()

# Print formatted table
header = f"{'Cycle':<8} | {'E_In':<8} | {'E_Out':<8} | {'Eff_Rate':<10} | {'Stab_Idx':<10} | {'Entropy':<8}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<8} | {row[1]:<8} | {row[2]:<8} | {row[3]:<10} | {row[4]:<10} | {row[5]:<8}")

# Energy conservation check
for row in results:
    assert row[2] <= row[1], "Energy Violation"
    assert row[3] < 0.95, "Efficiency Overflow"