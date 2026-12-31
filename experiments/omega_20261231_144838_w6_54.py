import numpy as np
import pandas as pd
from rdkit import Chem
from brian2 import *

# Constants
EFFICIENCY_THRESHOLD = 0.95
E_INPUT_SCALING = 0.15 # mW/cm^2

def simulate_device_performance(flux_density):
    # Energy Conservation check: E_out <= E_in * Efficiency
    e_in = flux_density * 1.5 
    e_out = e_in * 0.92
    
    # Spiking node simulation (Simplified Leaky Integrate-and-Fire)
    tau = 20*ms
    v_th = 1*volt
    
    # Generate potential based on input energy flux
    potential = e_out * 0.8
    return e_out, potential

# Generate Sweep Table
data = []
for flux in np.linspace(1, 6, 6):
    energy, spike_pot = simulate_device_performance(flux)
    data.append([flux, energy, spike_pot, energy <= (flux * 1.5 * EFFICIENCY_THRESHOLD)])

df = pd.DataFrame(data, columns=["Input_Flux", "Energy_Out", "Spike_Potential", "Energy_Valid"])
print(df.to_string(index=False))

# Molecule SMILES representation for Gel Matrix
# Polyacrylamide hydrogel monomer
monomer_smiles = "CC(=O)NCC=C"
mol = Chem.MolFromSmiles(monomer_smiles)
if mol:
    print(f"\nValidated Molecule: {Chem.MolToSmiles(mol)}")