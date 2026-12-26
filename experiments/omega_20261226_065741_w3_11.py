import numpy as np
import brian2
from brian2 import ms, NeuronGroup, start_scope, run

def simulate_cycle(n_steps=6):
    # Use numpy directly to avoid namespace conflicts with brian2 units
    time = np.linspace(0, 10, n_steps)
    degradation_energy = 0.85 * np.exp(-0.1 * time) 
    stability_metric = 0.95 * np.tanh(time) - 0.1 * np.random.normal(0, 0.1, n_steps)
    efficiency = 80 + 10 * np.sin(time) 
    
    header = f"{'Time_ms':<10} | {'Degradation_J':<15} | {'Stability':<10} | {'Eff_%':<8} | {'Mode'}"
    print(header)
    print("-" * len(header))
    for i in range(n_steps):
        mode = "Stable" if stability_metric[i] > 0.5 else "Buckled"
        print(f"{time[i]:<10.2f} | {degradation_energy[i]:<15.4f} | {stability_metric[i]:<10.4f} | {efficiency[i]:<8.2f} | {mode}")

simulate_cycle(6)

start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
G.tau = 10*ms
G.I = 1.5
run(50*ms)