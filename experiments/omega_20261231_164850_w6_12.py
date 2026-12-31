import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from brian2 import start_scope, NeuronGroup, ms, run

# Simulation of the Adaptive Catalytic Interface
# Energy conservation: E_out <= E_in (k * efficiency <= 1.0)
# Efficiency constraint: < 0.95
def simulate_system(pollutant_concentration_in):
    # k represents the conversion factor of the catalytic scaffold
    k = 0.90
    # Efficiency is strictly capped below 0.95
    efficiency = 0.94
    e_out = k * pollutant_concentration_in * efficiency
    return e_out

# RDKit validation of the ligand
smiles_core = "Oc1ccc(O)cc1" 
mol = Chem.MolFromSmiles(smiles_core)
is_valid = mol is not None

# Header for the required 6-row table
print(f"{'Input_Conc':<12} | {'E_Out_Energy':<12} | {'Valid_Scaffold':<12} | {'Status':<12}")
print("-" * 55)

# Numerical sweep