import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_circuit_sim():
    def model(y, t):
        v = y