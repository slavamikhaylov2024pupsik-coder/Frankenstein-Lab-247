import numpy as np
from brian2 import PoissonGroup, NeuronGroup, Synapses, Network, defaultclock, ms, Hz
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Validation of the Degrad