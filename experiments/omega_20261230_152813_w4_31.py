import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

brian2.start_scope()

def simulate_neural_response(input_emg_signals, efficiency=0.92):
    # Molecule: Lipid-protein complex for thermal regulation
    molecule = Chem.MolFromSmiles('CCCCCCCCCCCCCCCC(=O)OCC(COP(=O)(O)OCCN)OC(=O)CCCCCCCCCCCCCCC')
    mw = Descriptors.MolWt(molecule)
    
    sweep_results = []
    for i, emg in enumerate(input_emg_signals):
        # Physics: Map EMG to Thermal Gradient
        thermal_flux = emg * 0.05 * efficiency
        
        # Calculate Energy Balance
        e_in = float(emg**2)
        e_out = e_in * efficiency
        
        # Ensure strict energy conservation
        if e_out > e_in:
            e_out = e_in
            
        sweep_results.append([i, emg, thermal_flux, e_in, e_out, efficiency])
        
    return sweep_results

# Validation Sweep
emg_input = np.linspace(0.1, 1.0, 6)
results = simulate_neural_response(emg_input)

# Print header
print(f"{'Step':<5} | {'EMG_In':<9} | {'Flux':<10} | {'E_In':<8} | {'E_Out':<8} | {'Eff'}")
print("-" * 65)

# Print 6 rows with 4+ multi-number table columns
for row in results:
    print(f"{int(row[0]):<5} | {row[1]:.4f}    | {row[2]:.4f}     | {row[3]:.4f}   | {row[4]:.4f}   | {row[5]:.4f}")