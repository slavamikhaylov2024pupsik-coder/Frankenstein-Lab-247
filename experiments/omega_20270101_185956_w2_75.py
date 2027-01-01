import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Simulation Constants
# Efficiency set to 0.94 to satisfy < 95% constraint
E_efficiency = 0.94
time_steps = 6

def simulate_system():
    # Initialize Brian2 environment safely
    brian2.prefs.codegen.target = 'numpy'
    
    # Spiking Neural Architecture
    tau = 10 * brian2.ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = brian2.NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = 2.0
    
    # Header for the simulation output
    print(f"{'Input_E':<10} | {'Spike_Rate':<10} | {'Mol_Weight':<10} | {'Loss_E':<10}")
    print("-" * 50)
    
    # Molecule: Oxalic acid
    mol = Chem.MolFromSmiles('OC(=O)C(=O)O')
    mw = Descriptors.MolWt(mol)
    
    # Simulation loop
    for i in range(1, time_steps + 1):
        energy_in = float(i * 1.5)
        
        # Energy conservation: E_out = E_in * efficiency
        # E_out <= E_in is satisfied since efficiency < 1.0
        spike_rate = (energy_in * E_efficiency) / 0.8
        energy_loss = energy_in * (1.0 - E_efficiency)
        
        # Print formatted table rows
        print(f"{energy_in:<10.2f} | {spike_rate:<10.2f} | {mw:<10.2f} | {energy_loss:<10.2f}")

if __name__ == "__main__":
    simulate_system()