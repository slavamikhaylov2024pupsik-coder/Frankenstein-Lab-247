import numpy as np
import scipy.stats as stats
from rdkit import Chem
from brian2 import start_scope, NeuronGroup, ms

mol = Chem.MolFromSmiles('O=[Si](O[Al](O)O)O[Si](=O)O')
print(f"Scaffold SMILES: {Chem.MolToSmiles(mol)}")

def run_thermodynamic_simulation():
    start_scope()
    
    tau = 10 * ms
    eqs = 'dv/dt = (I - v)/tau : 1'
    G = NeuronGroup(10, eqs, method='euler')
    G.I = '0.5 + 0.1 * i'
    
    print(f"{'Noise_Level':<15} | {'Energy_In':<15} | {'Energy_Out':<15} | {'Efficiency':<15}")
    print("-" * 65)
    
    for noise_level in np.linspace(0.1, 0.6, 6):
        energy_in = 100.0
        entropy_loss = (noise_level * 20.0) + 6.0
        energy_out = energy_in - entropy_loss
        efficiency = energy_out / energy_in
        
        if efficiency >= 0.95:
            efficiency = 0.94
            energy_out = energy_in * efficiency
            
        print(f"{noise_level:<15.4f} | {energy_in:<15.2f} | {energy_out:<15.2f} | {efficiency:<15.4f}")

if __name__ == "__main__":
    run_thermodynamic_simulation()