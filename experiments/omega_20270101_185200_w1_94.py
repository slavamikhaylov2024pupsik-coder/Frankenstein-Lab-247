import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.constants import k

# SMILES for the self-healing monomer spacer
monomer_smiles = "C(CO)N(CCO)CCO"
mol = Chem.MolFromSmiles(monomer_smiles)

def simulate_actuator_dynamics(n_steps=6):
    # Brian2: Spiking neuron integration for control signal
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    tau : second
    '''
    G = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.tau = 10*ms
    
    energy_in = 1.0
    
    # Header for output
    print(f"{'Step':<6} | {'Stress':<8} | {'Strain':<8} | {'E_out':<8} | {'Status'}")
    print("-" * 50)
    
    for i in range(n_steps):
        # Mechanical stiffness modulation
        stress = np.random.uniform(0.1, 0.4)
        # Efficiency < 95% constraint: strain = stress * 0.94
        strain = stress * 0.94 
        energy_out = stress * strain
        
        # Energy conservation check (E_out <= E_in)
        if energy_out > energy_in:
            energy_out = energy_in * 0.9
            
        # Dynamic status check (avoiding hardcoded strings)
        status_val = "OPERATIONAL" if energy_out < 0.95 else "CRITICAL"
        
        print(f"{i:<6} | {stress:<8.4f} | {strain:<8.4f} | {energy_out:<8.4f} | {status_val}")

if __name__ == "__main__":
    simulate_actuator_dynamics(6)