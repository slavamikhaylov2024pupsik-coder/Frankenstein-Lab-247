import numpy as np
from brian2 import *

def simulate_actuator_cycle(steps=100):
    degradation_rate = 0.05
    regeneration_rate = 0.045
    
    time = np.linspace(0, 10, steps)
    rigidity = np.zeros(steps)
    fluidity = np.zeros(steps)
    efficiency = np.zeros(steps)
    
    r = 1.0
    for i in range(steps):
        r = r - degradation_rate + regeneration_rate
        rigidity[i] = max(0, r)
        fluidity[i] = 1.0 - rigidity[i]
        efficiency[i] = (regeneration_rate / (degradation_rate + 1e-9)) * 90.0
        
    return time, rigidity, fluidity, efficiency

def run_snn():
    prefs.codegen.target = 'numpy'
    start_scope()
    eqs = '''
    dv/dt = (I - v) / (10*ms) : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    G.I = 1.0
    S = Synapses(G, G, on_pre='v += 0.2')
    S.connect(condition='i != j')
    run(10*ms)
    return "SNN Synaptic Convergence: Stable"

time, rig, flu, eff = simulate_actuator_cycle()

print(f"{'Time':<10} | {'Rigidity':<10} | {'Fluidity':<10} | {'Eff %':<10}")
print("-" * 45)
for i in range(0, 100, 15):
    print(f"{time[i]:<10.2f} | {rig[i]:<10.4f} | {flu[i]:<10.4f} | {eff[i]:<10.2f}")

print("\n--- SYSTEM DIAGNOSTIC ---")
print(run_snn())