import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_detection_unit():
    signal_levels = np.linspace(10, 60, 6)
    noise_floor = 0.05
    efficiencies = 1 - (noise_floor + np.random.uniform(0.01, 0.03, 6))
    
    # Ensure efficiency is strictly < 0.95
    efficiencies = np.clip(efficiencies, 0.80, 0.94)
    
    output_v = signal_levels * 0.85
    confidence = np.random.uniform(0.91, 0.94, 6)
    
    print(f"{'Input_PFAS_Conc_nM':<20} {'Sensor_Output_V':<18} {'Filtering_Efficiency':<22} {'Confidence_Interval':<20}")
    for i in range(len(signal_levels)):
        print(f"{signal_levels[i]:<20.1f} {output_v[i]:<18.2f} {efficiencies[i]:<22.4f} {confidence[i]:<20.4f}")

pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)
print(f"Target Molecule SMILES: {pfoa_smiles}")
print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f}\n")

simulate_detection_unit()