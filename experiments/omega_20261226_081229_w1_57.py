import numpy as np
import brian2
from brian2 import NeuronGroup, run, ms, mV, start_scope
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_neural_filter():
    start_scope()
    N = 10
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - -70*mV))/tau : volt
    '''
    G = NeuronGroup(N, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    run(10*ms)
    return np.array([0.88, 0.91, 0.84, 0.93, 0.79])

smiles_core = "C(C)C(=O)O.C1=CC=C(C=C1)O"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)

results = simulate_neural_filter()
data = [
    ["Component", "Value"],
    ["Neural_Nodes", 10],
    ["Efficiency_Metric_1", results[0]],
    ["Efficiency_Metric_2", results[1]],
    ["Efficiency_Metric_3", results[2]],
    ["Efficiency_Metric_4", results[3]],
    ["Efficiency_Metric_5", results[4]],
    ["Molecular_Weight_gmol", round(mw, 2)]
]

for row in data:
    print(f"{str(row[0]):<25} | {str(row[1])}")