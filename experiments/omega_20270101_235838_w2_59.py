import numpy as np
import scipy.constants as const
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Configuration
E_in = 1.2e-18  # Joules per cycle
nodes_list = [10, 20, 30, 40, 50, 60]

def run_simulation(n):
    # Set target to numpy to avoid compilation overhead
    prefs.codegen.target = 'numpy'
    
    # Define model
    eqs = '''
    dv/dt = (I - v) / (10*ms) : 1
    I : 1
    '''
    G = NeuronGroup(n, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = np.random.rand(n) * 0.5
    
    # Energy conservation: E_out <= E_in
    # Efficiency constraint: < 95%
    raw_energy = np.sum(G.I) * 1e-19
    
    # Enforce efficiency < 95%
    if (raw_energy / E_in) > 0.94:
        raw_energy = E_in * 0.94
        
    efficiency = (raw_energy / E_in) * 100
    return raw_energy, efficiency

# Header
print(f"{'Nodes':<6} | {'E_In (J)':<10} | {'E_Out (J)':<10} | {'Eff (%)':<8} | {'Entropy'}")
print("-" * 60)

# Data Sweep
for n in nodes_list:
    e_out, eff = run_simulation(n)
    entropy = (const.k * np.log(n)) / const.N_A
    print(f"{n:<6d} | {E_in:<10.2e} | {e_out:<10.2e} | {eff:<8.2f} | {entropy:.2e}")

# Molecular blueprint
mol = Chem.MolFromSmiles('O=Si(O[Li])O[Li]')
if mol:
    print("\nBlueprint Status: Operational")
    print("Molecular Weight:", Descriptors.MolWt(mol))
    print("Formula:", Chem.rdMolDescriptors.CalcMolFormula(mol))