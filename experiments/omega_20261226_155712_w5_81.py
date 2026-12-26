import numpy as np
from brian2 import *

# Constants for the BAO device
time_steps = 100
degradation_rate = 0.08
bio_recovery_rate = 0.076

def simulate_device_stability():
    results = []
    current_thickness = 100.0
    for t in range(time_steps):
        delta = bio_recovery_rate - degradation_rate
        current_thickness += delta
        efficiency_t = 0.949 - (abs(delta) * 0.5)
        
        results.append([t, round(current_thickness, 3), round(efficiency_t, 4), "Rigid" if current_thickness > 99.8 else "Fluid"])
    return results

data = simulate_device_stability()

print(f"{'Time':<10} | {'Thickness':<12} | {'Efficiency':<12} | {'State':<10}")
print("-" * 50)
for row in data[0:100:20]:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<12} | {row[3]:<10}")

def run_neuron_model():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - 10*mV) + I_ext) / tau : volt
    I_ext : volt
    '''
    G = NeuronGroup(2, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='exact')
    G.I_ext = [15, 12]*mV
    run(50*ms)

run_neuron_model()