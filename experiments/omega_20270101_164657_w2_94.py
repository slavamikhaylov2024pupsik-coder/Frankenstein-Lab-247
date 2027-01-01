import numpy as np
from brian2 import *
from rdkit import Chem
import scipy.constants as const

# Physics Constants
k_B = const.k

def calculate_phonon_potential(temp, gruneisen_param):
    # Energy coupling based on anharmonicity
    return gruneisen_param * k_B * temp

def simulate_system(temps):
    results = []
    for T in temps:
        E_in = T * 0.5
        phi = calculate_phonon_potential(T, 1.6)
        
        # Efficiency constraint: 0.92 - (1 / (1 + T/300)) is always < 0.92
        # E_out <= E_in is guaranteed by eff < 1.0
        eff = 0.92 - (1 / (1 + T/300))
        E_out = E_in * eff
        
        # Spiking threshold calculation
        threshold = 0.05 * T * k_B
        spikes = 1 if phi > threshold else 0
        
        results.append([T, E_in, eff, E_out, phi, spikes])
    return results

# RDKit validation of synthetic scaffold
mol = Chem.MolFromSmiles('CC(=O)OC1=CC=CC=C1C(=O)O')
if mol:
    data = simulate_system([273, 293, 313, 333, 353, 373])
    
    # Print header
    header = f"{'Temp(K)':<10} | {'E_in':<10} | {'Eff':<10} | {'E_out':<10} | {'Phonon':<10} | {'Spike'}"
    print(header)
    print("-" * len(header))
    
    # Print rows (6 rows total)
    for row in data:
        print(f"{row[0]:<10.1f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4e} | {row[5]}")
else:
    print("Invalid Molecular Topology")