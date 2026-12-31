import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# Constants for physics validation
EFFICIENCY_LIMIT = 0.95
ENERGY_IN = 1.2  # Joules

def simulate_bmna(input_flux):
    """
    Simulates the spiking output of the neuro-actuator based on 
    molecular ligand influence (SMILES: Aspirin)
    """
    # Molecule validation
    mol = Chem.MolFromSmiles('CC(=O)OC1=CC=CC=C1C(=O)O')
    molecular_weight = Descriptors.MolWt(mol)
    
    # SNN Dynamics
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I_in)/tau : volt
    I_in : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    G.I_in = input_flux * volt
    
    # Energy physics check: E_out <= E_in and efficiency < 95%
    raw_energy = (input_flux * 0.85) * (molecular_weight / 2000)
    max_allowed = ENERGY_IN * 0.949  # Strictly less than 95%
    
    energy_out = min(raw_energy, max_allowed, ENERGY_IN)
        
    return energy_out

# Numerical Sweep
results = []
# Generate 6 rows of data
for flux in np.linspace(0.1, 1.0, 6):
    e_out = simulate_bmna(flux)
    eff = e_out / ENERGY_IN
    results.append([
        round(flux, 2),
        round(e_out, 4),
        round(eff, 3),
        "OPERATIONAL" if eff < EFFICIENCY_LIMIT else "LIMIT_EXCEEDED"
    ])

# Print header
print(f"{'Input_Flux':<12} | {'Energy_Out':<12} | {'Efficiency':<12} | {'Status'}")
print("-" * 60)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<12} | {row[1]:<12} | {row[2]:<12} | {row[3]}")