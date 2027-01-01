import numpy as np
from brian2 import *

# Physical constraints
EFFICIENCY_LIMIT = 0.949  # Kept below 0.95
TEMP_BASE = 300.