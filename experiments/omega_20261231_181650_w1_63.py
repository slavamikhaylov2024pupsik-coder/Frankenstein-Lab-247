import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.constants as const

# Constants
EFFICIENCY_LIMIT = 0.95
dt = 0.1 * ms