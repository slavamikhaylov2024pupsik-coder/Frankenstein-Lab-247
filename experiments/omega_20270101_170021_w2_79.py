import numpy as np
from scipy.integrate import odeint
import sys

# Physics-constrained simulation parameters
# Energy conservation: E_out <= E_in
# Efficiency constraint: