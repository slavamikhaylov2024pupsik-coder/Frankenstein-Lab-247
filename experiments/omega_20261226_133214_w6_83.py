import numpy as np
import brian2 as b2
from rdkit import Chem
import pandas as pd

# Reset Brian2 preferences to avoid environment-specific compilation errors
b2.prefs.codegen.target = 'numpy'

def simulate_lattice_dynamics():
    duration = 100 * b2.ms
    # Use a simple leaky integrate-and-fire model
    G = b2.NeuronGroup(10, 'dv/dt = (I - v)/tau : 1', threshold='v > 0.8', reset='v = 0', method='euler')
    G.tau = 10 * b2.ms
    G.I = 1.0
    
    mon = b2.SpikeMonitor(G)
    b2.run(duration)
    return mon.count / (duration/b2.ms)

# Molecular structure
smiles = "C=Cc1ccc(cc1)C=Cc2ccc(cc2)O[C@@H](C)C(=O)O" 
mol = Chem.MolFromSmiles(smiles)

# Data representation of efficiency
data = {
    'Cycle_Step': np.arange(1, 7),
    'Decay_Rate_MeV': [14.1, 14.3, 14.5, 14.7, 14.9, 15.0],
    'Structural_Rigidity_GPa': [4.2, 4.1, 3.9, 3.7, 3.5, 3.3],
    'Liquid_Flow_Viscosity_PaS': [0.8, 0.85, 0.92, 1.05, 1.15, 1.25],
    'Energy_Fusion_Eff': [0.94, 0.93, 0.91, 0.89, 0.87, 0.85]
}

df = pd.DataFrame(data)
print(df.to_string(index=False))

# Validation
if mol:
    print(f"\n[INFO] Molecular graph valid: {Chem.MolToMolBlock(mol)[:20]}...")
else:
    print("[ERROR] Invalid SMILES")

# Run simulation
spike_rates = simulate_lattice_dynamics()
print(f"[INFO] Mean spike rate: {np.mean(spike_rates):.2f} Hz")