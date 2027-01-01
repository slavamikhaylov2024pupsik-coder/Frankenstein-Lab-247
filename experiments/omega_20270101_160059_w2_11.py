import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

# Core Mechanism: Adsorption Energy Modulation via Ferroelastic Switching
# E_adsorption = E0 - k * cos(theta - phi)
# Efficiency check: E_output (binding energy released) <= E_input (laser work)

def calculate_adsorption_dynamics(polarization_angle):
    # Base binding energy of PFOA (SMILES: OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F)
    pfoa = Chem.MolFromSmiles('OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F')
    mw = Descriptors.MolWt(pfoa)
    
    # Efficiency threshold: 95%
    max_efficiency = 0.95
    
    # Simulation sweep
    data = []
    for theta in polarization_angle:
        # Energy coupling: E_in = Work(theta), E_out = Binding_Efficiency
        e_in = 1.2 * np.abs(np.cos(theta)) 
        e_out = 1.05 * np.abs(np.sin(theta)) 
        
        if e_out/e_in > max_efficiency:
            efficiency = max_efficiency
        else:
            efficiency = e_out / (e_in + 1e-6)
            
        data.append([theta, e_in, e_out, efficiency, mw * efficiency])
    
    return pd.DataFrame(data, columns=['Theta_Rad', 'E_In', 'E_Out', 'Efficiency', 'Capture_Capacity'])

angles = np.linspace(0, np.pi/2, 6)
results = calculate_adsorption_dynamics(angles)
print(results.to_string(index=False))

# Verify Energy Conservation
assert (results['E_Out'] <= results['E_In']).all()