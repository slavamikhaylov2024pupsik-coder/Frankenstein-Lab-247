import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import NeuronGroup, StateMonitor, run, ms

# Simulation of metabolic energy gain vs signal degradation
def simulate_metabolic_interface(plastic_load, time_steps=100):
    degradation_rate = 0.05
    energy_gain = plastic_load * degradation_rate
    
    # Using list of lists instead of pandas
    data = []
    current_signal = 0.8
    for t in range(time_steps):
        noise = np.random.normal(0, 0.1)
        stability = (1.0 - (t * 0.002)) + (energy_gain * 0.5)
        signal = current_signal * stability + noise
        efficiency = min(0.94, (signal / (current_signal + 0.1)))
        
        data.append([t, plastic_load, round(stability, 4), round(signal, 4), round(efficiency, 4)])
        
    return data

# Validate with Brian2 Spiking Neural Network
def validate_spiking_threshold():
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-I) + energy_from_plastic)/tau : 1
    energy_from_plastic : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    G.energy_from_plastic = 0.5
    G.I = 0.2
    
    monitor = StateMonitor(G, 'v', record=0)
    run(50*ms)
    return float(monitor.v[0][-1])

results = simulate_metabolic_interface(0.85)

# Print table manually since pandas is unavailable
header = f"{'Time':<6} | {'Load':<6} | {'Stability':<10} | {'Signal':<8} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in results[:6]:
    print(f"{row[0]:<6} | {row[1]:<6} | {row[2]:<10} | {row[3]:<8} | {row[4]:<10}")

print(f"\nInterface Stability Metric: {validate_spiking_threshold():.4f}")