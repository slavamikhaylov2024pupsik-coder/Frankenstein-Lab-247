import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# Brian2 namespace import fix to avoid namespace pollution/crash with standard modules
import brian2
brian2.start_scope()
from brian2 import NeuronGroup, default_clock, ms, mV, run

# 1. Molecular Topology Validation
smiles = "B1N2B3N1N2B3"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol) if mol else 104.5

# 2. Physics & Energy Conservation Constants
E_IN_BASE = 5.0  # Joules
EFFICIENCY_LIMIT = 0.92

def system_efficiency_model(v_acc, thickness):
    # Coupling factor based on hBN cathodoluminescence decay
    coupling_factor = np.exp(-thickness / 50.0) * (v_acc / 20.0)
    eff = EFFICIENCY_LIMIT * (1.0 / (1.0 + np.abs(1.0 - coupling_factor)))
    return min(eff, EFFICIENCY_LIMIT)

# 3. Spiking Neural Network (Brian2)
default_clock.dt = 0.1 * ms
tau = 10 * ms
eqs = '''
dv/dt = ((-v + 4.1*mV * input_drive) / tau) : volt (unless refractory)
input_drive : 1
'''
G = NeuronGroup(10, eqs, threshold='v > 2.0*mV', reset='v = 0*mV', refractory=5*ms, method='exact')
G.input_drive = np.linspace(0.5, 2.5, 10)
run(10 * ms)
spikes_count = len(G.i)

# 4. Numerical Sweep Table Generation
v_acc_sweep = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0]
thickness_sweep = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]

print("=== HOT-FDM 11.5D TOPOLOGICAL SYSTEM SWEEP ===")
print("V_acc(kV) | Thickness(nm) | Efficiency | E_out(J) | Spikes | MW(SMILES)")
print("-" * 75)

for v, th in zip(v_acc_sweep, thickness_sweep):
    eff = system_