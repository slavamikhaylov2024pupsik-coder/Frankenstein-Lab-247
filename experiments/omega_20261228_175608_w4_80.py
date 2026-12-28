import numpy as np
from brian2 import *

# Simulation of a spiking neural architecture for adaptive control
start_scope()

def simulate_na_bridge(n_neurons=100, duration=100*ms):
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    neurons = NeuronGroup(n_neurons, eqs, threshold='v>1', reset='v=0', method='euler')
    neurons.I = '0.5 + 0.2*rand()'
    
    mon = SpikeMonitor(neurons)
    run(duration)
    
    # Efficiency < 95% due to