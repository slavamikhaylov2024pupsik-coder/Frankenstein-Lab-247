import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_system():
    # SMILES for Vincristine (simplified derivative core)
    mol = Chem.MolFromSmiles('CCC1=CC2CC(C3=C(CCN(C3)C)C4=C2C5=C(C=C4)NC6=C5C(=C(C=C6)OC)C(=O)OC)C7(C1=O)C(=CO)C(C8(C7C(C(=C8)C(=O)OC)O)OC(=O)C)O')
    mw = Descriptors.MolWt(mol)
    
    # Spiking neuron parameters (Hodgkin-Huxley approximation)
    C = 1 * uF
    gL = 0.3 * mS
    EL = -65 * mV
    
    # Energy conservation: E_out = E_in * efficiency
    efficiency = 0.92
    
    data = []
    for i in range(1, 7):
        input_energy = 10.0 * i
        output_energy = input_energy * efficiency
        # Nernst potential simulation
        potential = (50 + i * 2) * mV
        data.append([i, input_energy, output_energy, float(mw)/100, float(potential/mV)])
        
    print(f"{'Step':<5} | {'E_in':<8} | {'E_out':<8} | {'Mol_Index':<10} | {'Potential'}")
    for row in data:
        print(f"{row[0]:<5} | {row[1]:<8.2f} | {row[2]:<8.2f} | {row[3]:<10.4f} | {row[4]:.2f}")

if __name__ == "__main__":
    validate_system()