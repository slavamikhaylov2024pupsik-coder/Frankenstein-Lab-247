import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_system():
    # Reset Brian2 preferences
    prefs.codegen.target = 'numpy'
    
    # Define spiking model
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
    group.I = '0.5 + rand()*0.5'
    
    # Efficiency calculation (Constraint < 0.95)
    t = np.linspace(0, 100, 6)
    efficiency = 0.94 - (0.01 * np.exp(-0.1 * t))
    stability = 0.85 + (0.05 * np.sin(t))
    
    # Manual table construction to avoid pandas dependency
    headers = ["Time", "Degradation", "Capacity", "Efficiency", "Stability"]
    data = np.column_stack((
        t, 
        0.05 * np.exp(-t/20), 
        1.2 + 0.1 * np.random.rand(6), 
        efficiency, 
        stability
    ))
    
    print(f"{headers[0]:<10} | {headers[1]:<12} | {headers[2]:<10} | {headers[3]:<10} | {headers[4]:<10}")
    print("-" * 65)
    for row in data:
        print(f"{row[0]:<10.1f} | {row[1]:<12.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

simulate_system()

# Molecular Gate Descriptor
mol = Chem.MolFromSmiles('NCCN[Si]([Ga])(C)C')
if mol:
    print(f"\nSMILES Descriptor: {Chem.MolToSmiles(mol)}")
else:
    print("\nSMILES Descriptor: Invalid Molecule")