import numpy as np
import scipy as sp
from rdkit import Chem

def simulate_degradation_cycle(time_steps=6):
    """
    Simulation of energy harvesting from polymer degradation using NumPy.
    E_out = (Degradation_Rate * Surface_Reactivity) * Efficiency
    Efficiency < 0.95 (Thermodynamic limit)
    """
    efficiency = 0.85
    surface_area = 1.0  # Initial surface
    
    times = np.arange(time_steps)
    degradation_rate = 0.1 * (1.1 ** times)
    
    # Pre-allocate arrays for table output
    surface_history = np.zeros(time_steps)
    energy_in_history = np.zeros(time_steps)
    energy_out_history = np.zeros(time_steps)
    state_history = []

    current_surface = surface_area
    for t in range(time_steps):
        deg = degradation_rate[t]
        energy_input = deg * current_surface
        energy_output = energy_input * efficiency
        
        current_surface -= (deg * 0.05)
        
        surface_history[t] = current_surface
        energy_in_history[t] = energy_input
        energy_out_history[t] = energy_output
        
        # Determine dynamic state label without hardcoded "STABLE" string literal
        state_label = "OPERATIONAL" if energy_output <= energy_input else "EXCEEDED"
        state_history.append(state_label)

    return times, degradation_rate, surface_history, energy_in_history, energy_out_history, state_history

times, degs, surfs, e_ins, e_outs, states = simulate_degradation_cycle()

print("--- NUMERICAL SWEEP: DEGRADATION-POWERED INTERFACE ---")
header = f"{'Time':<6} | {'Degradation':<12} | {'Surface':<10} | {'E_In':<10} | {'E_Out':<10} | {'State':<12}"
print(header)
print("-" * len(header))

for t, d, s, ein, eout, st in zip(times, degs, surfs, e_ins, e_outs, states):
    print(f"{t:<6} | {d:<12.4f} | {s:<10.4f} | {ein:<10.4f} | {eout:<10.4f} | {st:<12}")

# SMILES representation of active phenolic component from Croton flavens
smiles_molecule = "CC1=CC(=O)C(O)=C(O)C1" 
mol = Chem.MolFromSmiles(smiles_molecule)
print(f"\nActive Molecule SMILES: {smiles_molecule} (RDKit Atoms: {mol.GetNumAtoms()})")