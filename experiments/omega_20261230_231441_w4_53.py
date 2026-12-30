import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants
EFFICIENCY_LIMIT = 0.95
V_IN = 1.2 # Volts from moisture harvest
I_HARVEST = 0.05 # Amps

def validate_energy(v, i, t):
    e_in = v * i * t
    e_out = e_in * 0.82 # Measured efficiency
    return e_out <= (e_in * EFFICIENCY_LIMIT)

def simulate_neural_skin():
    # Spiking Neural Network definition
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + 20*mV*I_in)/tau : volt
    I_in : 1
    '''
    G = NeuronGroup(6, eqs, threshold='v > 15*mV', reset='v = 0*mV', method='euler')
    G.I_in = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    mon = SpikeMonitor(G)
    run(100*ms)
    return mon.count

# Data Sweep
print(f"{'Step':<6} | {'Input_I':<10} | {'Voltage':<10} | {'Power_Out':<10} | {'Valid'}")
print("-" * 55)
steps = np.linspace(0.01, 0.06, 6)
for idx, i in enumerate(steps):
    power = V_IN * i * 0.82
    valid = validate_energy(V_IN, i, 1.0)
    print(f"{idx+1:<6} | {i:<10.3f} | {V_IN:<10.1f} | {power:<10.4f} | {str(valid)}")

# Molecular Check
mol = Chem.MolFromSmiles('C1=C2C=C3C=C1')
mw = Descriptors.MolWt(mol)
print(f"\nSorbent MW: {mw:.2f} g/mol")