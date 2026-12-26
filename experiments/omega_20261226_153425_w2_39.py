import numpy as np
from brian2 import NeuronGroup, ms, run

def simulate_actuator_loop(cycles=6):
    degradation = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85]
    
    print(f"{'Cycle_Stage':<15} | {'Efficiency_%':<15} | {'Latency_ms':<15} | {'Control_Error':<15} | {'Phase':<10}")
    print("-" * 80)
    
    for d in degradation:
        efficiency = 94.2 * (1 - (d * 0.45))
        latency = 15 + (d * 100)
        control_error = 2.1 * (1 + d)
        phase = "Rigid" if d < 0.5 else "Fluid"
        
        print(f"{round(d, 2):<15} | {round(efficiency, 2):<15} | {round(latency, 2):<15} | {round(control_error, 2):<15} | {phase:<10}")

simulate_actuator_loop()

tau = 10 * ms
G = NeuronGroup(10, 'dv/dt = (I - v)/tau : 1', threshold='v > 1', reset='v = 0')
G.v = 'rand()'
I_vals = np.array([0.5, 0.8, 1.2, 0.9, 0.4, 0.2, 0.1, 0.05, 0.02, 0.01])
G.I = I_vals
run(10 * ms)