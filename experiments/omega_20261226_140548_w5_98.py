import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, start_scope

# Constants for the physical-neural cycle
n_neurons = 50
tau = 20 * ms
v_rest = -70 * mV
v_thresh = -50 * mV

def simulate_system():
    header = ["Iter", "Stress", "Degradation", "Synaptic_Density", "Latency_ms", "Efficiency"]
    results = [header]
    
    for iteration in range(6):
        stress = np.random.uniform(0.1, 0.9)
        degradation_rate = 0.05 + (0.1 * stress)
        efficiency = 0.94 - (degradation_rate * 2)
        
        synaptic_density = 100 * degradation_rate
        latency = 5.0 / (degradation_rate + 0.01)
        
        results.append([
            iteration + 1,
            round(stress, 3),
            round(degradation_rate, 4),
            round(synaptic_density, 2),
            round(latency, 2),
            round(efficiency, 4)
        ])
    return results

data = simulate_system()
for row in data:
    print(f"{str(row[0]):<6} | {str(row[1]):<8} | {str(row[2]):<12} | {str(row[3]):<16} | {str(row[4]):<12} | {str(row[5]):<10}")

start_scope()
eqs = '''
dv/dt = (-(v-v_rest) + I)/tau : volt
I : volt
'''
group = NeuronGroup(n_neurons, eqs, threshold='v > v_thresh', reset='v = v_rest')
print(f"\nSNN initialized with {n_neurons} neurons in adaptive silicon-oxide matrix.")