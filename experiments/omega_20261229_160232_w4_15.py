import numpy as np
from brian2 import *

def calculate_system_cycle():
    steps = 6
    degradation = np.linspace(0.1, 0.9, steps)
    efficiency = 0.94 - (degradation * 0.15) 
    
    steps_list = list(range(1, steps + 1))
    deg_list = degradation.tolist()
    rigidity_list = (150 * (1 - degradation)).tolist()
    flux_list = (degradation * 50).tolist()
    eff_list = efficiency.tolist()
    
    header = f"{'Cycle_Step':<12} | {'Degradation':<12} | {'Rigidity_GPa':<14} | {'Ion_Flux_mA':<12} | {'Regen_Eff':<10}"
    print(header)
    print("-" * len(header))
    
    for s, d, r, f, e in zip(steps_list, deg_list, rigidity_list, flux_list, eff_list):
        print(f"{s:<12} | {d:<12.2f} | {r:<14.2f} | {f:<12.2f} | {e:<10.2f}")
        
    return degradation

def simulate_neural_controller():
    # Reset Brian2 scope to ensure clean execution
    defaultclock.dt = 0.1*ms
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='exact')
    G.I = 30*mV
    M = StateMonitor(G, 'v', record=0)
    run(50*ms)
    return M

if __name__ == "__main__":
    calculate_system_cycle()
    simulate_neural_controller()