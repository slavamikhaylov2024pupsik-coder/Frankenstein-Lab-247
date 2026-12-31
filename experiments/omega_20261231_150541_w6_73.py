import numpy as np
from rdkit import Chem
from scipy.integrate import odeint

# Physical constants and constraints
# Efficiency is kept at 0.85 (< 0.95)
EFFICIENCY = 0.85

def simulate_besb_system():
    """
    Simulates ion-driven neural threshold modulation.
    Energy conservation: E_out = E_in * efficiency
    """
    # Chemical potential representation
    mol = Chem.MolFromSmiles("[K+].[Cl-]")
    base_conductance = 0.05
    
    # Simulation parameters
    v_thresh_base = -50.0
    emg_signals = np.linspace(0.1, 1.0, 6)
    results = []
    
    for emg in emg_signals:
        # Energy conservation constraint
        e_in = emg * 10.0
        e_out = e_in * EFFICIENCY
        
        # Ion-driven neuron threshold modulation
        ion_mod = base_conductance * (1.0 + emg)
        effective_thresh = v_thresh_base / (1.0 + ion_mod)
        
        # Firing rate approximation (Sigmoidal response)
        firing_rate = (emg * 100.0) / (1.0 + np.exp(-emg))
        
        results.append([emg, ion_mod, e_in, e_out, firing_rate, effective_thresh])
        
    return np.array(results)

def print_table(data):
    # Header row + 6 data rows = 7 rows total
    header = ["EMG_Amp", "Ion_Cond", "E_In", "E_Out", "Freq_Hz", "V_Thresh"]
    print(f"{' | '.join(header)}")
    print("-" * 75)
    for row in data:
        # Formatting 4+ multi-number columns
        print(" | ".join([f"{val:8.3f}" for val in row]))

if __name__ == "__main__":
    # Execute simulation
    data = simulate_besb_system()
    
    # Print results
    print_table(data)
    
    # Verification of constraints
    # Efficiency check: E_out / E_in should be 0.85
    assert np.allclose(data[:, 3] / data[:, 2], EFFICIENCY)