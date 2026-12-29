import numpy as np
from scipy import constants
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_actuator_dynamics():
    """
    Simulates molecular actuator dynamics ensuring E_out <= E_in 
    and efficiency < 0.95.
    """
    # Molecular scaffold analysis
    smiles = "C1=CC=C(C=C1)N=C(C)C"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    
    # Simulation parameters
    voltages = np.linspace(0.1, 0.9, 6)
    results = []
    
    for v_in in voltages:
        # Energy input based on potential
        energy_in = (v_in**2) * constants.k
        
        # Efficiency constraint: 0.80 <= eff < 0.95
        # Ensures energy conservation: E_out = E_in * efficiency
        efficiency = 0.80 + (v_in * 0.1)
        if efficiency >= 0.95:
            efficiency = 0.9499
            
        energy_out = energy_in * efficiency
        
        # Deformation index based on molecular weight and potential
        deformation = np.log1p(mw * v_in) / 100.0
        
        results.append([v_in, energy_in, energy_out, efficiency, deformation])
        
    return np.array(results)

# Execute simulation
data = simulate_actuator_dynamics()

# Print header
header = ["V_in", "E_in", "E_out", "Eff", "Def_Index"]
print(f"{' | '.join(header)}")

# Print 6 rows of data
for row in data:
    print(" | ".join([f"{x:.6f}" for x in row]))