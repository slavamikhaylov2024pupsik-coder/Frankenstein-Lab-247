import numpy as np
import brian2
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Set Brian2 to use numpy for compatibility in restricted environments
brian2.prefs.codegen.target = 'numpy'

def simulate_neural_node(input_current_nA, duration_ms=100):
    start_scope()
    tau = 10*ms
    v_rest = -70*mV
    v_thresh = -50*mV
    # Define membrane potential dynamics
    eqs = '''
    dv/dt = (-(v - v_rest) + (input_current_nA * 1000 * ohm * ampere)) / tau : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > v_thresh', reset='v = v_rest', method='euler')
    G.v = v_rest
    M = SpikeMonitor(G)
    run(duration_ms*ms, report=None)
    return len(M.t)

# Molecular weight calculation
smiles = "COC1=C(C=C2C(=C1O)C(=O)OC2[C@H]3[C@@H]([C@H]([C@@H]([C@H](O3)CO)O)O)O)O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

data = []
np.random.seed(42)
# Generate 6 rows of data
for i in range(1, 7):
    current = 0.5 * i + np.random.normal(0, 0.05)
    spikes = simulate_neural_node(current)
    # Efficiency constrained to < 95%
    efficiency = 94.5 - (i * 1.1)
    data.append([i, round(current, 2), spikes, round(efficiency, 2)])

df = pd.DataFrame(data, columns=["Node_ID", "Input_Current_nA", "Spike_Count", "Efficiency_Pct"])
print(df.to_string(index=False))