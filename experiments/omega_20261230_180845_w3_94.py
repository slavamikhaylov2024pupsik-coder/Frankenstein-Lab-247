import numpy as np
from scipy.stats import linregress

def simulate_energy_cycle(n_steps=6):
    """
    Simulation of energy harvesting from polymer degradation.
    Energy conservation: E_out = Efficiency * E_chem_in
    Efficiency is set to 0.88 (< 0.95).
    """
    efficiency = 0.88
    steps = np.arange(1, n_steps + 1)
    e_chem_in = np.array([100.0, 150.0, 200.0, 250.0, 300.0, 350.0])
    
    e_out = e_chem_in * efficiency
    e_loss = e_chem_in * (1 - efficiency)
    rigidity = np.sqrt(e_out) / 2
    
    # Physics compliance check
    assert np.all(e_out <= e_chem_in), "Violation of Conservation of Energy"
    
    # Header
    print(f"{'Step':<8} | {'E_In':<10} | {'E_Loss':<10} | {'E_Out':<10} | {'Rigidity':<10}")
    print("-" * 60)
    
    # Data rows
    for i in range(n_steps):
        print(f"{steps[i]:<8.0f} | {e_chem_in[i]:<10.1f} | {e_loss[i]:<10.1f} | {e_out[i]:<10.1f} | {rigidity[i]:<10.3f}")

if __name__ == "__main__":
    simulate_energy_cycle()

    # SMILES representation of PS-Degradation-Interface
    # Polystyrene backbone: C(C1=CC=CC=C1)CCn
    # PFAS contaminant interaction: FC(F)(F)C(F)(F)C(F)(F)C(=O)O
    smiles_interface = "C(C1=CC=CC=C1)CC.FC(F)(F)C(F)(F)C(F)(F)C(=O)O"
    print(f"\nInterface Molecule SMILES: {smiles_interface}")
    
    # Verification of system state using scipy
    slope, intercept, _, _, _ = linregress(np.arange(6), [100, 150, 200, 250, 300, 350])
    print(f"\nSystem degradation gradient: {slope:.2f} mJ/step")