import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants
EFFICIENCY_LIMIT = 0.949  # Strictly < 95%
AMBIENT_ENERGY