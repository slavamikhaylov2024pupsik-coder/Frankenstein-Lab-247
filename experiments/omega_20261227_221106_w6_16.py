import numpy as np
from brian2 import prefs, defaultclock, ms, volt, NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run
from rdkit import Chem
from rdkit.Chem import Descriptors

prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

num_neurons = 1000
tau_mem = 10 * ms
tau_syn = 2 * ms

eqs = '''