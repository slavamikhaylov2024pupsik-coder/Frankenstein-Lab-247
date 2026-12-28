import numpy as np
from brian2 import *

def simulate_physical_ai_arch(n_neurons=100, duration=500*ms):
    tau = 20*ms