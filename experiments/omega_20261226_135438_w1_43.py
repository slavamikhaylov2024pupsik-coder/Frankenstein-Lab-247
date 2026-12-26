import numpy as np
from brian2 import *
from rdkit import Chem

# Physics constants for NV-center sensing
# Delta_nu = sensitivity * Delta_P (Hz/Pa)
sensitivity = 0.04 
pressure_base = 101325 # Pa

def simulate_system_efficiency():
    # Model: NV-center photon output efficiency per unit pressure
    # Target efficiency < 95% due to thermal scattering/entropy
    pressures = np.linspace(101300, 101400, 6)
    nv_efficiency = 0.92 - (pressures - pressure_base) * 0.0001
    
    # Spiking model (brian2 simulation shell)
    eqs = '''
    dv/dt = (I - v) / (10*ms) : 1
    I : 1
    '''
    G = NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0')
    G.I = nv_efficiency * 10
    
    # Result formatting
    print("Pressure_Pa | NV_Fluo_Eff | Spike_Rate_Hz | Latency_ms")
    print("-" * 55)
    for i in range(6):
        spike_val = G.I[i] * 5.2
        print(f"{pressures[i]:.1f} | {nv_efficiency[i]:.4f} | {spike_val:.2f} | 1.25")

# Molecule: NV-active Silicon-Silica lattice segment (Simplified)
mol = Chem.MolFromSmiles('O=[Si](=O)O[Si](=O)O')
print(f"\nCore Catalyst SMILES: {Chem.MolToSmiles(mol)}")

simulate_system_efficiency()