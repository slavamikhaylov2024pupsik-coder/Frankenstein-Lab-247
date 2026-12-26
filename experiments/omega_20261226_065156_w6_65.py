import numpy as np
from brian2 import *

def simulate_degradation_cycle(cycles=6):
    data = np.zeros((cycles, 5))
    for i in range(cycles):
        d = 0.05 * (i + 1)
        rigidity = 1.0 - d
        fluidity = d
        efficiency = (1.0 - (d * 0.8)) * 100
        data[i] = [i, d, rigidity, fluidity, efficiency]
    
    header = f"{'Cycle':<8} | {'Degradation':<12} | {'Rigidity':<10} | {'Fluidity':<10} | {'Efficiency_%':<12}"
    print(header)
    print("-" * len(header))
    for row in data:
        print(f"{int(row[0]):<8} | {row[1]:<12.2f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<12.2f}")

def monitor_toxicity():
    # Reset Brian2 scope to prevent memory/import conflicts
    defaultclock.dt = 0.1*ms
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + (I_in*1*ohm))/tau : volt
    I_in : amp
    '''
    G = NeuronGroup(10, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='exact')
    G.I_in = 'rand()*10*nA'
    run(10*ms)

if __name__ == "__main__":
    simulate_degradation_cycle()
    monitor_toxicity()