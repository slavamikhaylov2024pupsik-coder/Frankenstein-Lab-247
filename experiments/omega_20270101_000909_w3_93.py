import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# Constant: Heat of degradation for Guanidine derivative (kJ/mol)
H_DEG = 120.5 

def simulate_system():
    # 1. Molecular Stability Analysis (RDKit)
    # Guanidine-based crosslinker SMILES
    smi = "NC(=N)N" 
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    
    # 2. Spiking Neural Controller (Brian2)
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I) / tau : 1
    v_rest : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.v_rest = 0
    G.I = 1.5 
    
    mon = SpikeMonitor(G)
    run(100*ms)
    
    # 3. Energy Sweep Table
    # E_out = (I * efficiency) - (Degradation_Loss)
    results = []
    eff = 0.92
    for input_energy in np.linspace(100, 600, 6):
        degradation_loss = H_DEG * 0.1 
        output_energy = (input_energy * eff) - degradation_loss
        results.append([input_energy, degradation_loss, output_energy])
    
    return results

data = simulate_system()
print("Input_E | Loss_E | Output_E")
print("-" * 25)
for row in data:
    print(f"{row[0]:.1f} | {row[1]:.1f} | {row[2]:.1f}")