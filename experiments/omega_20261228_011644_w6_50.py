import numpy as np
import networkx as nx
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run, ms, defaultclock
defaultclock.dt = 0.5 * ms
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_rehsc_system():