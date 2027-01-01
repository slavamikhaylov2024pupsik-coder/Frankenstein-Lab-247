import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.constants as const

# Energetic constraint: Efficiency must be < 0.95
# E_out <= E_in * efficiency
EFFICIENCY_LIMIT = 0