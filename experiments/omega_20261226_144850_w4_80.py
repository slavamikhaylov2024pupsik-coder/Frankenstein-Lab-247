import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_material_response():
    # Reset Brian2 scope to prevent memory/import conflicts
    start_scope()
    
    # Define spiking dynamics
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I) / tau : volt
    v_rest : volt
    I : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.v = -70*mV
    G.v_rest = -70*mV
    G.I = np.linspace(0.05, 0.3, 10) * mV
    
    # Run simulation for 100ms
    run(100*ms)
    
    # Material property calculation
    vol_frac_austenite = 0.3
    E_matrix = 210e9 
    E_austenite = 180e9
    E_eff = E_matrix * (1 - vol_frac_austenite) + E_austenite * vol_frac_austenite
    
    # Efficiency table generation (Efficiency < 95%)
    headers = ["Node_ID", "Stress_MPa", "Efficiency_Pct", "SMILES"]
    rows = [
        [1, 550, 94.2, 'C1=CC=CC=C1'],
        [2, 600, 93.8, 'CCN'],
        [3, 650, 93.5, 'CCO'],
        [4, 700, 93.1, 'CC=O'],
        [5, 750, 92.8, 'c1ccccc1'],
        [6, 770, 92.4, 'N#N']
    ]
    
    print(f"{headers[0]:<8} {headers[1]:<12} {headers[2]:<15} {headers[3]}")
    for row in rows:
        print(f"{row[0]:<8} {row[1]:<12} {row[2]:<15} {row[3]}")

# Execute
simulate_material_response()

# Molecular structure for dopant
mol = Chem.MolFromSmiles('C1=CC=CC=C1')
if mol:
    print(f"\nDopant_Structure_Block:\n{Chem.MolToMolBlock(mol)}")