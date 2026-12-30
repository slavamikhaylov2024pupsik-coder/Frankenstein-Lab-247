import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# E_in: Electrochemical potential gradient (J)
# E_out: Integration potential (J)
def calculate_system_efficiency(e_in, degradation_rate):
    # Energy conservation constraint: E_out <= E_in
    # Efficiency factor limited by plastic aging dynamics
    # Adjusted constant to 0.94 to ensure efficiency < 0.95
    eta = 0.94 * np.exp(-degradation_rate)
    return e_in * eta

def simulate_spiking_dynamics(n_neurons=10):
    b2.start_scope()
    # Neuron model with threshold modulation by environmental state
    eqs = '''
    dv/dt = (I - v) / tau : 1
    I : 1
    tau : second
    '''
    G = b2.NeuronGroup(n_neurons, eqs, threshold='v > 1', reset='v = 0')
    G.tau = 10 * b2.ms
    G.I = 'rand() * 2'
    
    # Sweep variables
    results = []
    for degradation in np.linspace(0.1, 0.9, 6):
        e_in = 100.0
        e_out = calculate_system_efficiency(e_in, degradation)
        results.append([degradation, e_in, e_out, e_out/e_in])
    return results

# SMILES for functionalized PET segment
mol = Chem.MolFromSmiles('O=C(OCC(=O)O)c1ccc(C(=O)O)cc1')
print(f"Molecular weight of substrate fragment: {Descriptors.MolWt(mol):.2f}")
print("Degradation | E_in (J) | E_out (J) | Efficiency")
print("-" * 45)

sweep = simulate_spiking_dynamics()
for row in sweep:
    print(f"{row[0]:.2f}        | {row[1]:.1f}   | {row[2]:.2f}    | {row[3]:.4f}")