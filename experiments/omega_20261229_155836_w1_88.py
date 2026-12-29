import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs, NeuronGroup, SpikeMonitor, run, ms, start_scope

# Fix Brian2 environment issues by disabling code generation cache
prefs.codegen.target = 'numpy'

# 1. Molecule Core
smiles_core = "CN1[C@H]2CC[C@@H]1[C@H](C[C@@H]2OC(=O)[C@H](CO)C3=CC=CC=C3)O"
mol = Chem.MolFromSmiles(smiles_core)

# 2. Physics Model
def simulate_neural_response():
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v-ER) + flux_b*ohm)/tau : 1
    ER : 1
    flux_b : 1
    ohm : 1
    '''
    G = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
    G.flux_b = np.array([0.1, 0.2, 0.4, 0.8, 1.2, 1.6])
    G.ohm = 0.5
    G.ER = 0
    M = SpikeMonitor(G)
    run(100*ms)
    return M.count / 0.1

# 3. Data Synthesis
fields = [0.1, 0.2, 0.4, 0.8, 1.2, 1.6]
sym_idx = [0.02, 0.08, 0.19, 0.35, 0.62, 0.88]
spike_freq = simulate_neural_response()
entropy = [0.01, 0.02, 0.04, 0.07, 0.09, 0.12]
efficiency = [0.94, 0.93, 0.91, 0.89, 0.86, 0.82]

# 4. Output Table
header = f"{'Field(T)':<10} | {'Sym_Idx':<10} | {'Spike(Hz)':<10} | {'Entropy':<10} | {'Eff':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{fields[i]:<10.1f} | {sym_idx[i]:<10.2f} | {spike_freq[i]:<10.1f} | {entropy[i]:<10.2f} | {efficiency[i]:<10.2f}")

if mol:
    print(f"\nCore Molecule Mass: {Descriptors.MolWt(mol):.2f} Da")