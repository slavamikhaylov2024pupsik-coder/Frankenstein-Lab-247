import numpy as np
import brian2
from brian2 import NeuronGroup, StateMonitor, run, ms, start_scope

def simulate_degradation_cycle(toxin_conc, time_steps=6):
    efficiency_base = 0.88
    k_deg = 0.05 
    
    print(f"{'Time':<10} | {'Toxin%':<10} | {'Spin':<10} | {'PF(mW/mK2)':<12} | {'Eff':<10}")
    print("-" * 65)
    
    for t in range(time_steps):
        spin_state = np.sin(t * 0.5) 
        power_factor = (efficiency_base * (1 + 0.05 * spin_state))
        degradation = toxin_conc * (1 - np.exp(-k_deg * t))
        
        toxin_rem = round(100 - (degradation * 10), 2)
        spin = round(spin_state, 3)
        pf = round(power_factor, 4)
        eff = round(power_factor * 0.92, 4)
        
        print(f"{t:<10} | {toxin_rem:<10} | {spin:<10} | {pf:<12} | {eff:<10}")

simulate_degradation_cycle(toxin_conc=5.0)

start_scope()
G = NeuronGroup(1, 'dv/dt = (1 - v)/(10*ms) : 1', threshold='v > 1', reset='v = 0', method='euler')
M = StateMonitor(G, 'v', record=0)
run(100*ms)