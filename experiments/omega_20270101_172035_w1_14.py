import numpy as np
from brian2 import *

# Simulation of the Rigid-Fluid cycle using SNN thresholding
# Energy balance: E_out = E_in * efficiency - E_loss(viscosity)
# Efficiency constraint: < 95%