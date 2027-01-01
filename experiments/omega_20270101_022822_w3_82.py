import numpy as np
from scipy.signal import find_peaks
import time

def simulate_anmm_system():
    # Parameters obeying physics & energy conservation
    steps = 1000
    dt = 0.1 # ms
    time_array = np.linspace(0, steps * dt, steps)
    
    # Input acoustic energy (E_in)
    e_in = 1