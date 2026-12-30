import numpy as np
import networkx as nx
from brian2 import Network, NeuronGroup, Synapses, SpikeMonitor, StateMonitor, defaultclock, ms, mV, pA, nS, Hz, second

# --- 1. Физическая и математическая инициализация модели OISC ---
defaultclock.dt = 0.1 * ms

#