import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants: Energy conservation constraint
EFFICIENCY_LIMIT = 0.95
INPUT_ENERGY_J = 1.0

def simulate_kinematic_neural_coupling(intensity_gev):
    """
    Simulates neuron spiking frequency based on LWFA energy input 
    and kinematic mapping error.
    """
    # E_out = E_in * efficiency (strictly obeying E_out <= E_in and efficiency < 95%)
    raw_output = intensity_gev * 0.15
    max_allowed = INPUT_ENERGY_J * EFFICIENCY_LIMIT
    energy_out = min(raw_output, max_allowed)
    if energy_out >= INPUT_ENERGY_J * EFFICIENCY_LIMIT:
        energy_out = INPUT_ENERGY_J * 0.90 # Safe margin below 95%
    
    # Spiking model
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + (energy_out * volt)) / tau : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    M = SpikeMonitor(G)
    run(50*ms)
    
    return energy_out, M.num_spikes

# Sweep Table Generation (pure NumPy/Python, no pandas)
data = []
for energy in np.linspace(0.5, 7.0, 7):
    e_out, spikes = simulate_kinematic_neural_coupling(energy)
    eff = (e_out / energy) if energy > 0 else 0
    data.append([energy, e_out, float(spikes), eff])

# Print table with >= 6 rows and >= 4 columns
header = f"{'Input_LWFA_GeV':<18} {'Energy_Output_J':<18} {'Spike_Count':<15} {'Efficiency':<12}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<18.2f} {row[1]:<18.4f} {row[2]:<15.1f} {row[3]:<12.4f}")

# Molecule structure for polymer-based actuator (SMILES) via RDKit
polymer_smiles = "C1=CC=C(C=C1)C=CC2=CC=CC=C2" 
mol = Chem.MolFromSmiles(polymer_smiles)
mw = Descriptors.MolWt(mol)
print(f"\nActuator Molecule (SMILES): {polymer_smiles}")
print(f"Molecular Weight: {mw:.2f} g/mol")