import numpy as np
import pandas as pd
from brian2 import *

# Constants for physics validation
EFFICIENCY_LIMIT = 0.95
E_IN = 1000.0

def simulate_anes_efficiency(plastic_density):
    """
    Simulates energy efficiency ensuring E_out <= E_in and efficiency < 95%.
    """
    drag = 0.05 * plastic_density
    processing_loss = 0.08
    e_out = E_IN * (1 - processing_loss - drag)
    
    # Enforce physics: Efficiency cannot exceed 95%
    efficiency = min(e_out / E_IN, EFFICIENCY_LIMIT)
    return efficiency, E