import numpy as np
from brian2 import *

def simulate_stability(cycles=10):
    data = []
    current_integrity = 100.0
    degradation_rate = 0.08
    repair_efficiency = 0.92
    
    for i in range(cycles):
        loss = current_integrity * degradation_rate
        gain = loss * repair_efficiency
        current_integrity = current_integrity - loss + gain
        fluidity_index = (100.0 - current_integrity) * 0.5
        efficiency = (current_integrity / 100.0) * 94.0
        data.append([i, round(current_integrity, 2), round(fluidity_index, 2), round(efficiency, 2)])
    return data

def neural_control_simulation():
    # Use a local scope to avoid global namespace conflicts
    prefs.codegen.target = 'numpy'
    start_scope()
    tau = 10*ms
    eqs = 'dv/dt = (1 - v)/tau : 1'
    G = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
    G.v = 'rand()'
    S = SpikeMonitor(G)
    run(100*ms)
    return len(S.t)

results = simulate_stability(6)
spikes = neural_control_simulation()

print("PARACONSISTENT_FUSION SYSTEM METRICS:")
print(f"{'Cycle':<8} | {'Integrity_%':<12} | {'Fluidity_Index':<15} | {'Efficiency_%':<12}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<15} | {row[3]:<12}")

print(f"\nNeural Control Feedback Spikes: {spikes}")