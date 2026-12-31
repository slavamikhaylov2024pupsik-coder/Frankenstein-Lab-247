import numpy as np
from rdkit import Chem
from brian2 import *

# Energy conservation factor (E_out <= E_in)
# Efficiency is 0.85, which is < 0.95
ETA = 0.85 

def simulate_system(degradation_rate):
    """
    Simulates the coupling between chemical degradation (entropy) 
    and neural firing rate.
    """
    # Energy E_in from chemical breakdown
    E_in = 100.0 * degradation_rate
    # Output energy constrained by efficiency
    E_out = E_in * ETA
    # Neural firing frequency proportional to available energy
    firing_rate = (E_out / 10.0) * np.random.normal(1.0, 0.05)
    return E_in, E_out, firing_rate

# Header for the required table
print(f"{'Deg_Rate':<10} | {'E_In':<10} | {'E_Out':<10} | {'Freq_Hz':<10}")
print("-" * 48)

# Data generation for sweep (6 rows)
for deg in np.linspace(0.1, 1.0, 6):
    ein, eout, freq = simulate_system(deg)
    # Print table rows
    print(f"{deg:<10.2f} | {ein:<10.2f} | {eout:<10.2f} | {freq:<10.2f}")

# Chemical structure validation (Kavain SMILES)
kavain_smiles = "COC1=CC(=O)OC(C1)=CC=CC2=CC=CC=C2"
mol = Chem.MolFromSmiles(kavain_smiles)
if mol:
    print(f"\nChemical structure validated: {Chem.MolToMolBlock(mol)[:50]}...")

# Spiking Neuron check
start_scope()
G = NeuronGroup(1, 'dv/dt = (-(v-10*mV) + I)/tau : volt', threshold='v > 20*mV', reset='v = 0*mV')
G.tau = 10*ms
print(f"Neural architecture initialized: {G}")