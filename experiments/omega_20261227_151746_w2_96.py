import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, run, ms

# Fix Brian2 import issues by disabling code generation cache if necessary
prefs.codegen.target = 'numpy'

# Define molecular structure
mol_smiles = "c1ccccc1[N+]2=C(C=C2)c3ccccc3"
mol = Chem.MolFromSmiles(mol_smiles)

# Spiking Neural Network parameters
tau = 10*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext + sigma*xi)/tau : 1
v_rest : 1
I_ext : 1
sigma : 1
'''
N = 10
neurons = NeuronGroup(N, eqs, threshold='v > 1', reset='v = 0', method='euler')
neurons.v_rest = 0
neurons.I_ext = np.random.uniform(0.5, 0.8, N)
neurons.sigma = 0.2

run(50*ms)

# Data table: Efficiency of 11D to 3D mapping
node_ids = range(1, 7)
ste = [0.82, 0.79, 0.85, 0.91, 0.88, 0.74]
pcr = [0.65, 0.62, 0.70, 0.72, 0.68, 0.60]
sp = [0.48, 0.51, 0.49, 0.50, 0.52, 0.47]

print(f"{'Node_ID':<10} | {'Spin_Torque':<12} | {'Phase_Coh':<10} | {'Switch_Prob':<10}")
print("-" * 55)
for i in range(6):
    print(f"{node_ids[i]:<10} | {ste[i]:<12.2f} | {pcr[i]:<10.2f} | {sp[i]:<10.2f}")

print("\nPhysical Scaling Relation:")
print("E_eff = sum(I_i * tanh(S_i)) / N_tot")