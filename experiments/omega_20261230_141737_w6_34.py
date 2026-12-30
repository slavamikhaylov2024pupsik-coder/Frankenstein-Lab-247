import numpy as np
import brian2 as b2

EFFICIENCY_FACTOR = 0.92
INPUT_ENERGY = 100.0

def run_simulation():
    stress_levels = np.linspace(1.0, 6.0, 6)
    results = []
    
    for s in stress_levels:
        entropy_loss = (s * 0.02)
        e_out = INPUT_ENERGY * EFFICIENCY_FACTOR * (1.0 - entropy_loss)
        
        if e_out > INPUT_ENERGY:
            e_out = INPUT_ENERGY
            
        pulse_freq = s * 15.5
        results.append((s, entropy_loss, e_out, pulse_freq))
    return results

data = run_simulation()

print(f"{'Stress':<10} | {'Entropy':<10} | {'E_out':<10} | {'Pulse_Hz':<10}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.2f} | {row[3]:<10.2f}")

b2.start_scope()
tau_val = 10 * b2.ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
neuron = b2.NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
neuron.tau = tau_val
neuron.I = 2.0

b2.run(50 * b2.ms)

print("-" * 50)
print(f"Simulation complete. Efficiency: {EFFICIENCY_FACTOR*100:.1f}%")