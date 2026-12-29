import numpy as np
from rdkit import Chem

# Physics constant: Efficiency limit
MAX_EFFICIENCY = 0.949  # Kept below 0.95 as requested

def simulate_cdst_dynamics(chirality_angle, input_energy):
    """
    Simulation of energy transmission through a chiral diamond interface.
    E_out = E_in * Efficiency(Chirality)
    """
    # Efficiency is a function of structural alignment (chirality)
    # Mapping angle to a bell curve efficiency profile
    efficiency = MAX_EFFICIENCY * np.exp(-((chirality_angle - 45)**2) / 2000)
    
    # Calculate output energy
    e_out = input_energy * efficiency
    
    # Spike frequency proportional to transmission efficiency
    spike_freq = e_out * 10.5
    
    return round(e_out, 4), round(spike_freq, 2), round(efficiency, 4)

# Generate sweep table
angles = np.linspace(0, 90, 6)
e_in = 100.0

# Header for the table
print(f"{'Angle':<10} | {'E_In':<10} | {'E_Out':<10} | {'Freq':<10} | {'Eff':<10}")
print("-" * 60)

# Data generation and printing
for angle in angles:
    energy_out, freq, eff = simulate_cdst_dynamics(angle, e_in)
    print(f"{angle:<10.2f} | {e_in:<10.1f} | {energy_out:<10.4f} | {freq:<10.2f} | {eff:<10.4f}")

# Chemical identity of the dopant (Boron-doped PCD precursor)
boron_dopant = Chem.MolFromSmiles('B')
if boron_dopant:
    print(f"\nCore Molecule/Dopant SMILES: {Chem.MolToSmiles(boron_dopant)}")