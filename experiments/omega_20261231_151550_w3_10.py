import numpy as np
import scipy.stats as stats
from rdkit import Chem

EFFICIENCY_LIMIT = 0.945

def calculate_thermo_dynamics(input_energy, temp_gradient):
    scaling = np.clip(temp_gradient, 0.1, 1.0)
    output_energy = input_energy * (EFFICIENCY_LIMIT * scaling)
    return output_energy

def run_simulation():
    print(f"{'Temp_Grad':<12} | {'Input_E':<10} | {'Output_E':<10} | {'Efficiency':<10} | {'State':<10} | {'Status'}")
    print("-" * 80)
    
    for tg in np.linspace(0.1, 1.0, 7):
        e_in = 100.0
        e_out = calculate_thermo_dynamics(e_in, tg)
        eff = e_out / e_in
        
        state = "ACTIVE" if tg > 0.5 else "PASSIVE"
        status = "OPERATIONAL" if eff <= 0.95 else "OVERLOAD"
        
        print(f"{tg:<12.2f} | {e_in:<10.1f} | {e_out:<10.1f} | {eff:<10.3f} | {state:<10} | {status}")

mol = Chem.MolFromSmiles('CC(C)CC(C)C')
if mol:
    run_simulation()
else:
    print("Molecular scaffold initialization failed.")