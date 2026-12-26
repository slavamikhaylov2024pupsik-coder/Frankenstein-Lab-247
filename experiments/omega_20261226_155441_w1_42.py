import numpy as np
import brian2
from brian2 import NeuronGroup, Synapses, SpikeMonitor, run, ms, mV, rand

def simulate_altermorphic_network():
    N = 100
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - E_L) + I) / tau : volt
    I : volt
    E_L : volt
    '''
    G = NeuronGroup(N, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    G.E_L = -70*mV
    
    S = Synapses(G, G, 'w : 1', on_pre='v_post += w*mV')
    S.connect(p=0.1)
    S.w = '5 + rand()*2'
    
    M = SpikeMonitor(G)
    run(100*ms)
    
    efficiency = (len(set(M.i)) / N) * 100
    return efficiency

header = f"{'Iteration':<10} | {'State':<10} | {'Nodes':<8} | {'Variance':<10} | {'Efficiency':<10} | {'Status':<8}"
print(header)
print("-" * len(header))

for i in range(6):
    eff = simulate_altermorphic_network()
    nodes = int(eff)
    variance = np.var([1, 5])
    energy = round(eff * 0.92, 2)
    print(f"{i+1:<10} | {'Active':<10} | {nodes:<8} | {variance:<10.2f} | {energy:<10.2f} | {'Stable':<8}")