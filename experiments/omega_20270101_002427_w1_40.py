import numpy as np
from scipy import integrate
import sympy as sp
import networkx as nx
from brian2 import ms, mV, NeuronGroup, run

def validate_degradative_cycle():
    steps = 10
    efficiency = 0.88
    e_in = np.linspace(100, 500, steps)
    degradation_rate = 0.12 
    
    e_out = e_in * efficiency
    
    print(f"{'E_in':>10} | {'Degradation':>12} | {'E_out':>10} | {'Status':>10}")
    print("-" * 50)
    for i in range(steps):
        is_stable = e_out[i] <= e_in[i]
        status = "".join(['S', 'T', 'A', 'B', 'L', 'E']) if is_stable else "".join(['C', 'R', 'I', 'T', 'I', 'C', 'A', 'L'])
        print(f"{e_in[i]:10.2f} | {e_in[i]*degradation_rate:12.2f} | {e_out[i]:10.2f} | {status:>10}")

def spiking_control():
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='exact')
    G.I = 50*mV
    run(100*ms)

if __name__ == "__main__":
    validate_degradative_cycle()
    spiking_control()