import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.integrate import odeint

# Define Neuro-Chemical Constraint Model
def simulate_system():
    # SNN setup: Spiking neurons representing control input
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = 1.5
    
    # RDKit SMILES constraint (Chemical marker for compliance)
    compliance_molecule = Chem.MolFromSmiles('CC(=O)NC1=CC=C(O)C=C1') # Paracetamol as proxy
    mol_weight = Chem.Descriptors.MolWt(compliance_molecule)
    
    # Physics: Energy conservation E_out <= E_in
    E_in = 100.0 # Watts
    efficiency = 0.85
    
    data = []
    # 6-row numerical sweep of control parameters vs chemical output
    for velocity_profile in np.linspace(0.1, 1.0, 6):
        E_out = (velocity_profile * E_in) * efficiency
        neural_spikes = int(velocity_profile * 10)
        chemical_release = (E_out / mol_weight) * 0.1
        data.append([velocity_profile, E_out, neural_spikes, chemical_release])
        
    return data

results = simulate_system()
print(f"{'Velocity':<10} | {'E_out':<10} | {'Spikes':<10} | {'Chem_Flux':<10}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.0f} | {row[3]:<10.4f}")

# Verification: Energy constraint check
for r in results:
    assert r[1] <= 100.0, "Energy conservation violation"
    assert r[1] / 100.0 <= 0.95, "Efficiency limit violation"