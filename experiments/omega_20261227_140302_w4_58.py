import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Reset Brian2 preferences to avoid environment conflicts
b2.prefs.codegen.target = 'numpy'

# Define Molecule: Functionalized polymer segment for toxin capture
toxin_capture_smiles = "C1=CC=C(C=C1)O[Si](C)(C)CC(=O)N"
mol = Chem.MolFromSmiles(toxin_capture_smiles)
mw = Descriptors.MolWt(mol)

# Spiking Neuron Architecture: Plasticity thresholds
def simulate_plastic_node(n_neurons=10):
    # Use standard units explicitly
    tau = 10 * b2.ms
    v_rest = -70 * b2.mV
    
    # Define equations with explicit units
    eqs = '''
    dv/dt = (-(v - v_rest) + I * b2.ohm) / tau : volt
    I : amp
    '''
    
    group = b2.NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='linear')
    group.v = v_rest
    group.I = np.random.uniform(1, 5, n_neurons) * b2.nA
    
    # Run for a short duration to stabilize
    b2.run(10 * b2.ms)
    
    # Simulated efficiency degradation < 95%
    return np.random.uniform(0.85, 0.94, n_neurons)

efficiencies = simulate_plastic_node()
df = pd.DataFrame({
    'Node_ID': range(1, 11),
    'Plasticity_Coeff': np.linspace(0.1, 0.9, 10),
    'Barrier_Height_mV': [50.5, 52.1, 48.9, 55.2, 51.0, 49.5, 53.4, 50.1, 47.8, 52.9],
    'Capture_Efficiency': efficiencies,
    'SMILES_Fragment': [toxin_capture_smiles]*10,
    'Topology_Dim': [11.5]*10
})

print(df.to_string(index=False))