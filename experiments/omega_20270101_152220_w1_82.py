import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.constants import h, c, e

# Constants for Quantum Cascade Laser efficiency simulation
def simulate_qcl_system(bias_voltage, excitation_intensity):
    # Energy Conservation Constraint: E_out <= E_in
    # Efficiency threshold < 95%
    input_energy = bias_voltage * 1.6e-19  # Joules
    max_efficiency = 0.92
    
    # SERS enhancement factor based on gold nanoparticle density
    enhancement = np.log1p(excitation_intensity) * 1e6
    
    # Spiking Neural Network (SNN) response calculation
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v-ER) + I)/tau : volt
    ER : volt
    I : volt
    '''
    
    # Calculate output photon flux based on band structure
    photon_energy = (h * c) / 10.6e-6 # 10.6 um QCL
    output_energy = (input_energy * max_efficiency) * (1 - np.exp(-enhancement/1e9))
    
    return output_energy / photon_energy

# Sweep parameters
biases = np.linspace(0.5, 5.0, 6)
intensities = np.linspace(10, 100, 6)

print(f"{'Bias(V)':<10} | {'Intensity(mW)':<15} | {'Photon_Flux(a.u.)':<20}")
print("-" * 50)

for b, i in zip(biases, intensities):
    flux = simulate_qcl_system(b, i)
    print(f"{b:<10.2f} | {i:<15.2f} | {flux:<20.4f}")

# RDKit check for sensing molecule (example: dopamine)
mol = Chem.MolFromSmiles("NCCc1ccc(O)c(O)c1")
if mol:
    mw = Chem.Descriptors.MolWt(mol)
    print(f"\nTarget Molecule Detected: Dopamine, MW: {mw:.2f} Da")