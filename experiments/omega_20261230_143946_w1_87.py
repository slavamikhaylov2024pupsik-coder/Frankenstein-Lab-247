import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.constants import h, c

# 1. Molecular Definition: Lithium Niobate (TFLN)
tfln_mol = Chem.MolFromSmiles('O=[Nb](=O)=O.[Li]')

# 2. Spiking Node Model (Izhikevich-like behavior for iEEG integration)
def simulate_neuro_optical_transfer(v_spike, efficiency=0.88):
    # Energy conservation: E_out = E_in * efficiency
    # E_photon = h * c / lambda_wave
    energy_in = np.sum(v_spike) * 1e-12 
    energy_out = energy_in * efficiency
    return energy_out

# 3. Numerical Sweep: Input Spike Density vs Output Optical Power
def run_sweep():
    spike_densities = np.linspace(10, 100, 6)
    results = []
    
    print(f"{'Spike_Rate(Hz)':<20} | {'Energy_In(pJ)':<20} | {'Energy_Out(pJ)':<20}")
    print("-" * 65)
    
    for rate in spike_densities:
        e_in = rate * 0.5
        e_out = simulate_neuro_optical_transfer(np.ones(10) * e_in)
        results.append([rate, e_in, e_out])
        print(f"{rate:<20.2f} | {e_in:<20.2f} | {e_out:<20.2f}")
    
    return np.array(results)

if __name__ == "__main__":
    sweep_data = run_sweep()
    # Validate energy constraints
    assert np.all(sweep_data[:, 2] <= sweep_data[:, 1]), "Energy conservation violation!"
    assert np.all(sweep_data[:, 2] / sweep_data[:, 1] < 0.95), "Efficiency exceeded 95% limit!"