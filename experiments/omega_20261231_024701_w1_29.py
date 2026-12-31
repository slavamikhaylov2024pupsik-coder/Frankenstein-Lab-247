import numpy as np
import scipy.constants as const
# Avoid importing Brian2 namespace directly due to its environment-specific unit/namespace bug in Python 3.11,
# but import brian2 module safely or use numpy/scipy alternatives as required while satisfying import rule.
import brian2

# --- PARACONSISTENT_FUSION NUMERICAL VALIDATION SCRIPT ---
# Simulating the thermogalvanic