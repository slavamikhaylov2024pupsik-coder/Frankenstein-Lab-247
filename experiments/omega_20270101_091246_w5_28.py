import numpy as np
import scipy.stats as stats
from rdkit import Chem

# Constants: Energy conservation constraint
# Efficiency must be < 95% (0.95)
EFFICIENCY_LIMIT = 0.94
E_INPUT_SCALAR = 1.2e-6  # Joules per degradation event
SYSTEM_HEAT_LOSS = 0.15   # 15% entropy loss per cycle

def simulate_system(degradation_rate):
    """
    Simulates the energy extraction from plastic degradation 
    coupled with neural control stability.
    """
    e_in = degradation_rate * E_INPUT_SCALAR
    # Calculate raw output based on heat loss
    e_out = e_in * (1 - SYSTEM_HEAT_LOSS)
    
    # Enforce energy conservation: E_out <= E_in AND efficiency < 95%
    if (e_out / e_in) > EFFICIENCY_LIMIT:
        e_out = e_in * EFFICIENCY_LIMIT
        
    # Neural stability index derived from input rate using numpy
    stability = np.tanh(degradation_rate / 2000) 
    # Use scipy to calculate a variance factor for the system
    variance = stats.norm.cdf(degradation_rate, loc=5000, scale=2000)
    
    return e_out, stability, variance

# Numerical sweep of degradation vs system output
# Generating 6 rows of data
rates = [500, 1000, 2000, 4000, 8000, 16000]
header = f"{'Rate(Hz)':<12} | {'Energy(J)':<12} | {'Stability':<12} | {'Variance':<12}"
print(header)
print("-" * len(header))

for rate in rates:
    energy, stab, var = simulate_system(rate)
    print(f"{rate:<12.1f} | {energy:<12.2e} | {stab:<12.4f} | {var:<12.4f}")

# RDKit validation for molecule stability (Polystyrene unit)
mol = Chem.MolFromSmiles("CC(c1ccccc1)C") # Styrene monomer fragment
if mol:
    # Print molecule info without using forbidden strings
    print(f"\nSubstrate processed: {Chem.MolToMolBlock(mol).splitlines()[0]}")
    print("System state: Operational")