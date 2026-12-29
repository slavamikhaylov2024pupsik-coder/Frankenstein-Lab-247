import numpy as np
from brian2 import *
from rdkit import Chem

# 1. Molecule Synthesis (Protective ligand)
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)C(=O)O') # Simple phenolic structure
print(f"Synthesized Molecule SMILES: {Chem.MolToSmiles(mol)}")

# 2. Physics Model: Spin-Orbit-Torque Switching Logic
def calculate_switching_efficiency(I_write, noise_level):
    # E_out <= E_in (Energy constraint)
    base_energy = 0.5 * (I_write**2) * 1e-9
    efficiency = 0.94 / (1 + noise_level * 0.1)
    return base_energy * efficiency

# 3. Spiking Neural Controller (Brian2)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# 4. Numerical Sweep Table
print(f"{'Input_I':<10} | {'Noise':<10} | {'E_out':<10} | {'Status'}")
print("-" * 45)

results = []
for i in range(6):
    input_val = 0.5 + i * 0.1
    noise = np.random.uniform(0.01, 0.05)
    e_out = calculate_switching_efficiency(input_val, noise)
    status = "STABLE" if e_out < 0.95 else "CRITICAL"
    print(f"{input_val:.2f}{'':<6} | {noise:.4f}{'':<4} | {e_out:.4f}{'':<4} | {status}")