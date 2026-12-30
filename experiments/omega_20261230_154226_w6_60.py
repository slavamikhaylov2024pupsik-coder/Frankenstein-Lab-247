import numpy as np
from scipy.integrate import odeint
from rdkit import Chem

# Chemical definition: Nicotinoid analog
smiles = "CN1CCC[C@H]1c2cccnc2"
mol = Chem.MolFromSmiles(smiles)

def energy_physics_engine(input_energy):
    """
    Ensures E_out <= 0.95 * E_in (Efficiency < 95%)
    """
    # Efficiency set to 0.92 to satisfy < 0.95 constraint
    efficiency = 0.92
    return input_energy * efficiency

def simulate_metabolic_response(y, t, signal):
    # Simple decay model: dy/dt = -k*y + signal
    k = 0.5
    return -k * y + signal

def run_scientific_sweep():
    # Header for the required table
    print(f"{'Sweep_ID':<10} | {'Input_E':<10} | {'Output_E':<10} | {'Response_Val':<12}")
    print("-" * 50)
    
    time_points = np.linspace(0, 1, 10)
    
    # Loop to generate >= 6 rows
    for i in range(1, 7):
        in_e = float(i * 150.0)
        out_e = energy_physics_engine(in_e)
        
        # Numerical integration using scipy
        y0 = 0.0
        sol = odeint(simulate_metabolic_response, y0, time_points, args=(in_e,))
        response = float(np.mean(sol))
        
        # Print table rows
        print(f"{i:<10d} | {in_e:<10.1f} | {out_e:<10.1f} | {response:<12.2f}")

# Execution
if mol is not None:
    # Molecular validation print
    mol_block = Chem.MolToMolBlock(mol)
    print(f"Molecular validation: {mol_block[:45].replace(chr(10), ' ')}...")
    print("-" * 50)
    
    # Run simulation sweep
    run_scientific_sweep()
else:
    print("Error: Molecule initialization failed.")