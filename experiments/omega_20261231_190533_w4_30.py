import numpy as np
import brian2
from brian2 import NeuronGroup, StateMonitor, SpikeMonitor, run, ms, mV, nA, Ohm, start_scope
from rdkit import Chem