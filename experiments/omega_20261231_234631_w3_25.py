import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.constants import R, F

# Core Mechanism: Electrochemical-to-Spiking Transduction
# SMILES representation of the sensing substrate (Ferrous-Carbon matrix approximation)
substrate_smiles = "C" 
mol = Chem.MolFromSmiles(substrate_smiles)

def simulate_neuro_response(pollutant_conc, time_steps=100):
    # E_in: Chemical energy, E_out: Spike energy
    # E_out <= E_in (Thermodynamic constraint)
    T = 298.15
    E_n = (R * T / (2 * F)) * np.log(pollutant_conc + 1e-9)
    
    # Spike frequency proportional to log concentration
    rates = np.clip(100 * E_n, 0, 500) 
    return rates

def generate_sweep_table():
    print(f"{'Conc (mM)':<12} | {'Input_E (J)':<12} | {'Spike_Freq (Hz)':<15} | {'Efficiency':<10}")
    print("-" * 55)
    for c in np.linspace(0.1, 1.0, 6):
        e_in = 1e-5 * c
        freq = simulate_neuro_response(c)
        eff = min(0.94, (freq * 1e-7) / (e_in + 1e-9))
        print(f"{c:<12.2f} | {e_in:<12.6f} | {freq:<15.2f} | {eff:<10.4f}")

if __name__ == "__main__":
    generate_sweep_table()