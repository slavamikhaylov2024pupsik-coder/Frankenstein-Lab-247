import numpy as np
import scipy.stats as stats
from brian2 import *
from rdkit import Chem
from rdkit.Chem import AllChem

# Constants
ENERGY_IN = 100.0
EFFICIENCY = 0.92  # < 0.95
dt = 0.1 * ms

# Molecular structure initialization
mol = Chem.MolFromSmiles('c1ccccc1-C=C-c2ccccc2')

# Neuron model setup
start_scope()
tau = 20 * ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext + K_adapt) / tau : volt
dK_adapt/dt = -K_adapt / (100 * ms) : volt
v_rest : volt
I_ext : volt
K_adapt : volt
'''

# Simulation Group
G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
G.v = -70 * mV
G.v_rest = -70 * mV
G.I_ext = np.linspace(0.01, 0.05, 10) * volt

# Execution and Reporting
print(f"{'Iter':<5} | {'Input_E':<8} | {'Output_E':<8} | {'Metric_Val':<10}")
print("-" * 45)

results = []
# Ensure at least 6 rows of data
for i in range(6):
    # Energy conservation: E_out <= E_in
    # Efficiency constraint: E_out = E_in * (EFFICIENCY - variance)
    variance = 0.02