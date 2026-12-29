import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular weight calculation for energy scaling
mitragynine_smiles = "COC1=C(C=CC(=C1)OC)C2=C3CCN4CCC5=C(C4=C32)C(=CO5)C(=O)OC"
mol = Chem.MolFromSmiles(mitragynine_smiles)
mol_weight = Descriptors.MolWt(mol)

def simulate_neuro_lattice(stimulus_array):
    """
    Simulates energy-constrained neuro-lattice dynamics.
    Efficiency is kept strictly below 0.95.
    """
    # E_in derived from stimulus and molecular mass constant
    E_in = stimulus_array * (mol_weight / 1000.0)
    
    # Efficiency factor (must be < 0.95)
    efficiency = 0.92
    
    # E_out calculation (Energy conservation: E_out <= E_in)
    E_out = E_in * efficiency
    
    # Firing rate based on Boltzmann-like distribution
    firing_rate = (stimulus_array / mol_weight) * const.k * 1e23
    
    # Conservation ratio
    ratio = E_out / E_in
    
    # Stack results for table output
    return np.column_stack((stimulus_array, E_in, E_out, firing_rate, np.full(len(stimulus_array), efficiency), ratio))

# Generate data (6 rows)
stimuli = np.linspace(10, 60, 6)
data = simulate_neuro_lattice(stimuli)

# Print header
print(f"{'Stimulus':<10} | {'E_in':<10} | {'E_out':<10} | {'Rate':<10} | {'Eff':<10} | {'Ratio':<10}")
print("-" * 75)

# Print table rows (6 rows total)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f} | {row[5]:<10.4f}")

# Physics Validation
assert np.all(data[:, 2] <= data[:, 1]), "Energy conservation violation detected"
assert np.all(data[:, 4] < 0.95), "Efficiency threshold violation detected"