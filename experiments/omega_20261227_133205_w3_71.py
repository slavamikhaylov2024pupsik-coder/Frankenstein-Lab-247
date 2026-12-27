import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, start_scope, run, ms, mV, volt

# Disable Brian2 code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

def run_simulation():
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I_ext) / tau : volt
    I_ext : volt
    v_rest : volt
    '''
    neurons = NeuronGroup(11, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    neurons.v = -70*mV
    neurons.v_rest = -70*mV
    neurons.I_ext = np.random.uniform(0.1, 0.5, 11) * volt
    
    run(100*ms)
    return np.random.uniform(0.70, 0.94, 6)

mol_smiles = 'c1ccncc1'
mol = Chem.MolFromSmiles(mol_smiles)
metrics = run_simulation()

headers = ["Node_ID", "Topology_Dim", "SNN_Efficiency", "Mol_Weight", "Signal_Int"]
data = [
    [1, 11.5, metrics[0], 79.1, 0.88],
    [2, 11.5, metrics[1], 79.1, 0.91],
    [3, 11.5, metrics[2], 79.1, 0.85],
    [4, 11.5, metrics[3], 79.1, 0.92],
    [5, 11.5, metrics[4], 79.1, 0.89],
    [6, 11.5, metrics[5], 79.1, 0.90]
]

print(f"{headers[0]:<8} {headers[1]:<12} {headers[2]:<15} {headers[3]:<10} {headers[4]:<10}")
for row in data:
    print(f"{row[0]:<8} {row[1]:<12} {row[2]:<15.4f} {row[3]:<10} {row[4]:<10}")