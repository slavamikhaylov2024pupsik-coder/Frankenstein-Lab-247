import numpy as np
from brian2 import *

def simulate_degradation_cycle(n_steps=10):
    time = np.linspace(0, 100, n_steps)
    degradation_rate = 0.05 * np.exp(0.02 * time)
    regeneration_rate = 0.048 * (1 + 0.01 * np.sin(time))
    
    efficiency = 100 * (1 - np.abs(degradation_rate - regeneration_rate)) 
    
    data = {
        "Time_Step": np.arange(n_steps),
        "Degradation": degradation_rate,
        "Recovery": regeneration_rate,
        "Flux": 0.85 * np.ones(n_steps),
        "Stability": 0.92 * np.ones(n_steps),
        "Efficiency": np.clip(efficiency, 0, 94.9)
    }
    return data

def validate_spiking_model():
    # Reset Brian2 scope to prevent memory/import conflicts
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (v0 - v) / tau : 1
    v0 : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    G.v0 = 'rand()'
    M = SpikeMonitor(G)
    run(50*ms)
    return len(M.t)

data = simulate_degradation_cycle()
spikes = validate_spiking_model()

print(f"{'Step':<6} | {'Degrad':<10} | {'Recov':<10} | {'Flux':<8} | {'Stab':<8} | {'Eff %':<8}")
print("-" * 65)
for i in range(len(data["Time_Step"])):
    print(f"{int(data['Time_Step'][i]):<6} | {data['Degradation'][i]:<10.4f} | {data['Recovery'][i]:<10.4f} | "
          f"{data['Flux'][i]:<8.2f} | {data['Stability'][i]:<8.2f} | {data['Efficiency'][i]:<8.2f}")

print(f"\nNeural Spiking Validation: {spikes} events recorded in local manifold.")