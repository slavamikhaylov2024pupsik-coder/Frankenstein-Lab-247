import numpy as np
from brian2 import *
import rdkit
from rdkit import Chem

# Constants for energy conservation
EFFICIENCY_LIMIT = 0.94  # Kept below 95%
BEAM_ENERGY_GEV = np.linspace(1.0, 5.0, 6)

def simulate_energy_throughput(beam_energy):
    """
    Simulates the energy transfer: LWFA electron beam -> Crystal Lattice.
    E_out = E_in * Efficiency * Lattice_Coupling
    """
    lattice_coupling = 0.88 
    energy_out = beam_energy * EFFICIENCY_LIMIT * lattice_coupling
    return energy_out

# Spiking Neural Network (SNN) Architecture
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'rand()'
run(10*ms)

# Data generation using standard lists instead of pandas
header = f"{'E_in(GeV)':<12} | {'Eff':<6} | {'Coupling':<10} | {'E_out(GeV)':<12} | {'Loss(GeV)':<10}"
print(header)
print("-" * len(header))

for e_in in BEAM_ENERGY_GEV:
    e_out = simulate_energy_throughput(e_in)
    thermal_loss = e_in - e_out
    
    # Print formatted rows
    print(f"{e_in:<12.2f} | {EFFICIENCY_LIMIT:<6.2f} | {0.88:<10.2f} | {e_out:<12.4f} | {thermal_loss:<10.4f}")

# SMILES representation for structural dopants
dopant_smiles = "[Si].[Si].[Al]"
mol = Chem.MolFromSmiles(dopant_smiles)
print(f"\nLattice Doping SMILES: {dopant_smiles}")
print(f"Molecular Weight: {Chem.Descriptors.MolWt(mol):.2f} g/mol")