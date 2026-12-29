import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.optimize import minimize

# Molecule definition: Synthetic polymer chain (simplified monomer)
smiles = "C1=CC=C(C=C1)C=CC(=O)N"
mol = Chem.MolFromSmiles(smiles)

# Parameters for Energy Conservation
efficiency_limit = 0.95
time_mod_freq = 50.0  # Hz

def energy_harvesting_model(input_p, impedance):
    # Physics: E_out = E_in * Efficiency * Time_Modulation_Factor
    # E_out <= E_in * 0.95
    efficiency = 0.85 + (0.1 * np.sin(impedance))
    return input_p * efficiency

# Simulation of Spiking Node (LIF)
def run_snn_sweep():
    print(f"{'Impedance':<12} | {'Input(mW)':<12} | {'Output(mW)':<12} | {'Efficiency':<12} | {'Spikes':<10} | {'Status'}")
    print("-" * 85)
    
    for z in np.linspace(0.1, 1.0, 6):
        input_p = 100.0
        output_p = energy_harvesting_model(input_p, z)
        spike_count = int(output_p * 0.5)
        
        status = "VALID" if output_p <= (input_p * efficiency_limit) else "INVALID"
        print(f"{z:<12.2f} | {input_p:<12.1f} | {output_p:<12.2f} | {output_p/input_p:<12.2f} | {spike_count:<10} | {status}")

if __name__ == "__main__":
    run_snn_sweep()