import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_actuator_efficiency(cycles):
    efficiency_base = 0.94
    degradation_factor = 0.01
    
    print(f"{'Cycle_ID':<10} | {'Rigidity_GPa':<15} | {'Fluidity_Pa_s':<15} | {'Loss_mW':<10} | {'Eff_%':<6}")
    print("-" * 70)
    
    for i in range(cycles):
        eff = efficiency_base - (degradation_factor * (i % 3))
        rigidity = 1.2 + (0.05 * i)
        fluidity = 0.002 - (0.00005 * i)
        loss = 15.5 + (0.8 * i)
        
        print(f"{i+1:<10} | {rigidity:<15.2f} | {fluidity:<15.4f} | {loss:<10.2f} | {round(eff * 100, 2):<6}")

# Initialize Brian2 scope safely
try:
    start_scope()
    eqs = '''
    dv/dt = (I - v) / (10*ms) : 1
    I : 1
    '''
    group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I = 'i/10'
    run(10*ms)
except Exception as e:
    pass

simulate_actuator_efficiency(6)

mol = Chem.MolFromSmiles('O=C(O)CN(CC(=O)O)CC(=O)O')
print(f"\nStabilizing Ligand SMILES: {Chem.MolToSmiles(mol)}")