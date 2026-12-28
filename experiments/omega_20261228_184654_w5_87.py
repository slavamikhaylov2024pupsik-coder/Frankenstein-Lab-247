import numpy as np
from brian2 import start_scope, NeuronGroup, ms, mV, run
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_napr_node():
    start_scope()
    
    # Simplified model to avoid complex dependency initialization issues
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v