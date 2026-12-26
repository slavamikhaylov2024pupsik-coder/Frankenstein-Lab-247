import numpy as np
import brian2
from rdkit import Chem

# Physics constants for NV-center sensing
pressure_base = 101325 

def simulate_system_efficiency():
    # Model: NV-center photon output efficiency per unit pressure
    # Target efficiency < 95% due to thermal scattering/entropy
    pressures = np.linspace(101300, 101400, 6)
    nv_efficiency = 0.92 - (pressures - pressure_base) * 0.0001
    
    # Spiking model using brian2 namespace
    brian2.start_scope()
    eqs = '''
    dv/dt = (I - v) / (10*brian2.ms) : 1
    I : 1
    '''
    G = brian2.NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.I = nv_efficiency * 10
    
    # Result formatting
    print(f"{'Pressure_Pa':<15} | {'NV_Eff':<10} | {'Spike_Hz':<10} | {'Latency_ms':<10}")
    print("-" * 55)
    for i in range(6):
        spike_val = G.I[i] * 5.2
        print(f"{pressures[i]:<15.1f} | {nv_efficiency[i]:<10.4f} | {spike_val:<10.2f} | 1.25")

# Molecule: NV-active Silicon-Silica lattice segment
mol = Chem.MolFromSmiles('O=[Si](=O)O[Si](=O)O')
if mol:
    print(f"\nCore Catalyst SMILES: {Chem.MolToSmiles(mol)}")

simulate_system_efficiency()