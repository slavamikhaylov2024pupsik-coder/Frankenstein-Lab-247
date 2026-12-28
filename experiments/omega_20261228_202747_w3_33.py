import numpy as np
from brian2 import *

def simulate_ancm_cycle(iterations=6):
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - El) + delta_t * exp((v - Vt) / delta_t) - w + I) / tau : volt
    dw/dt = (a *