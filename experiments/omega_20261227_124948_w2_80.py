import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV, start_scope

def simulate_filtration_cycle(n_steps=10):
    steps = np.arange(n_steps)
    adsorption_rate = 0.85 * (1 - 0.02 * steps) 
    degradation_power = 0.05 * steps            
    recovery_rate = 0.92 - (0.01 * steps)
    
    header = f"{'Cycle':<8} | {'Adsorption':<12} | {'Degradation':<12} | {'Recovery':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_steps):
        print(f"{i:<8} | {round(adsorption_rate[i], 3):<12} | {round(degradation_power[i], 3):<12} | {round(recovery_rate[i], 3):<10}")

def run_neural_monitor():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + I)/tau : volt
    I : volt
    '''
    group = NeuronGroup(1, eqs, threshold='v > 15*mV', reset='v = 0*mV', method='exact')
    group.I = 20*mV
    mon = SpikeMonitor(group)
    run(50*ms)
    return len(mon.t)

if __name__ == "__main__":
    simulate_filtration_cycle(6)
    print(f"\nNeural Spikes Detected: {run_neural_monitor()}")