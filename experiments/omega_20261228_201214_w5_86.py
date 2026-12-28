import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_cycle(steps=100):
    decay_rate = 0.05
    recovery_rate = 0.045
    integrity = 1.0
    
    data = np.zeros((steps, 3))
    
    for