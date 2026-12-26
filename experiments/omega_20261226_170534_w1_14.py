import numpy as np
from rdkit import Chem

def calculate_system_dynamics(cycles=6):
    energy_input = 100.0
    efficiency = 0.88
    
    header = f"{'Cycle_ID':<10} | {'Rigidity':<10} | {'Fluidity':<10} | {'Input_W':<10} | {'Output_W':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(cycles):
        degradation_gain = (np.random.rand() * 10) + 5
        power_output = (energy_input * efficiency) + degradation_gain
        entropy_loss = power_output * 0.12
        net_energy = power_output - entropy_loss
        
        rigidity = round(0.9 - (i * 0.05), 2)
        fluidity = round(0.1 + (i * 0.05), 2)
        eff = round(net_energy / (energy_input + degradation_gain), 3)
        
        print(f"{i+1:<10} | {rigidity:<10} | {fluidity:<10} | {round(energy_input, 2):<10} | {round(net_energy, 2):<10} | {eff:<10}")
        
        energy_input = net_energy * 0.95

monomer = Chem.MolFromSmiles('C=CC1=CC=CC=C1')
calculate_system_dynamics()
print(f"\nMolecular Scaffold: {Chem.MolToSmiles(monomer)}")