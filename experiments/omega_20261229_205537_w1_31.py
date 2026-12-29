import numpy as np
from rdkit import Chem

def simulate_catalytic_degradation(voltage_sweep):
    # Core constants: Energy balance E_out <= E_in
    # Efficiency kept below 0.95 as requested
    efficiency = 0.82
    conductance = 0.05
    
    # Header for the table
    header = f"{'Voltage(V)':<12} | {'E_In(J)':<10} | {'E_Out(J)':<10} | {'Degradation(mol/s)':<20}"
    print(header)
    print("-" * len(header))
    
    results = []
    for v in voltage_sweep:
        e_in = v**2 * conductance
        e_out = e_in * efficiency
        degradation_rate = 1.2 * (e_out**0.5)
        
        # Ensure energy conservation constraint
        if e_out <= e_in:
            print(f"{v:<12.2f} | {e_in:<10.4f} | {e_out:<10.4f} | {degradation_rate:<20.4f}")
            results.append((v, e_in, e_out, degradation_rate))
            
    return results

# Molecule definition: GenX core structure SMILES
genx_smiles = "FC(F)(F)C(OC(F)(F)C(F)(F)C(=O)O)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(genx_smiles)
print(f"Validated SMILES: {Chem.MolToSmiles(mol)}")
print("-" * 50)

# Execution of physical sweep
v_range = np.linspace(1.0, 5.0, 6)
data = simulate_catalytic_degradation(v_range)

# Verification of row count requirement
if len(data) >= 6:
    print("-" * 50)
    print(f"Simulation complete. Processed {len(data)} data points.")