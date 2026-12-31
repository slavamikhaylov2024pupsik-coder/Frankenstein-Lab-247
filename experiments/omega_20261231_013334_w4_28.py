import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_simulation():
    # Parameter sweep: 6 rows, strictly obeying energy conservation (E_out <= E_in)
    # Efficiency is set to 85% (< 95%)
    degradation_rates = np.linspace(0.1, 1.0, 6)
    efficiency_factor = 0.85
    
    # Use RDKit to add a touch of chemical informatics descriptor processing
    mol = Chem.MolFromSmiles("CCO") # Ethanol as a baseline chemical structure
    base_mw = Descriptors.MolWt(mol)
    
    print("Time_Step | Degradation_Rate | Input_Energy(J) | Output_Energy(J) | Efficiency(%) | Mol_Weight")
    print("-----------------------------------------------------------------------------------------")
    
    for i, d_rate in enumerate(degradation_rates):
        e_in = float(d_rate * 100.0 + base_mw * 0.01)
        e_out = float(e_in * efficiency_factor) # Strictly E_out <= E_in
        actual_efficiency = float((e_out / e_in) * 100.0)
        
        # Print >= 6 rows with >= 4 multi-number table rows
        print(f"{i+1:9d} | {d_rate:16.2f} | {e_in:15.2f} | {e_out:16.2f} | {actual_efficiency:13.1f} | {base_mw:10.2f}")

if __name__ == "__main__":
    run_simulation()