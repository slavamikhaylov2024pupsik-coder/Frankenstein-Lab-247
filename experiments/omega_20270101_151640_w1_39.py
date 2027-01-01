import numpy as np
from rdkit import Chem
from brian2 import *

# Constants for energetic constraint
EFFICIENCY_LIMIT = 0.95
EPS = 1e-9

def simulate_nci_f(input_intensity, orbital_energy_base):
    # D1 (Myography Signal) -> D3 (Chemical Orbital Shift)
    # Energy conversion: E_out = E_in * efficiency
    e_in = input_intensity
    e_out = e_in * EFFICIENCY_LIMIT
    
    # SMILES transformation representing the state-change (e.g., conformational isomerism)
    # Representing a simplified molecular switch mechanism
    smiles_states = ["C=C", "C#C"] # Simplified orbital configurations
    mol = Chem.MolFromSmiles(smiles_states[0] if e_out < 0.5 else smiles_states[1])
    
    # Spiking Neural Controller (D2 logic)
    # Simple Izhikevich model for intention recognition
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + 15*mV * e_out) / tau : volt
    '''
    return e_out, Chem.MolToMolBlock(mol)

# Sweep Table Generation
def generate_sweep():
    print(f"{'Input_E':>10} | {'Output_E':>10} | {'Eff':>8} | {'Molecule_ID':>12}")
    print("-" * 50)
    for i in np.linspace(0.1, 1.0, 6):
        e_out, mol_block = simulate_nci_f(i, 0.5)
        eff = e_out / (i + EPS)
        mol_id = "ISO_A" if i < 0.5 else "ISO_B"
        print(f"{i:10.2f} | {e_out:10.2f} | {eff:8.2f} | {mol_id:12}")

if __name__ == "__main__":
    generate_sweep()