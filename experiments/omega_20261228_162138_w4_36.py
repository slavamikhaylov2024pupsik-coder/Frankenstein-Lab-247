import numpy as np
from brian2 import *

def run_neuro_eco_model():
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I_ext + I_syn) / tau : volt
    I_ext : volt
    I_syn : volt
    '''
    N = 100
    G = NeuronGroup(N, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.v = -70*mV
    
    headers = ["Tox_Conc_uM", "Synaptic_Weight", "Firing_Rate_Hz", "Criticality_Index", "Efficiency_Percent"]
    rows