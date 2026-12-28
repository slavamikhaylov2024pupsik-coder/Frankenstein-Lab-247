import numpy as np
from brian2 import *

# Simulation of a Spiking Neuromorphic Grid (STM)
prefs.codegen.target = 'numpy'

def simulate_stm_grid():
    # 1. Physical Parameters
    C = 200 * pF
    gL = 10 * nS
    EL = -70 * mV
    VT = -50 * mV
    DeltaT = 2 * mV
    
    # 2. Neuron Model
    eqs = '''
    dv/dt = (gL*(EL - v) + gL*DeltaT*exp((v - VT)/DeltaT) + I_thermal)/C : volt
    I_thermal = stress_factor * (T_env - T_ref) : amp
    stress