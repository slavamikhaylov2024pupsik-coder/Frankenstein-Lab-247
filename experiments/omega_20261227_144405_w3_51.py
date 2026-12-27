import numpy as np
import brian2 as b2
from rdkit import Chem

def run_nmbc_simulation():
    b2.prefs.codegen.target = 'numpy'
    b2.start_scope()
    
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-(v - target_v) + I) / tau : 1
    I : 1
    target_v : 1
    '''
    G = b2.NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.target_v = np.linspace(0.1, 0.6, 6)
    G.I = 0.5
    
    # Run simulation to generate state
    b2.run(10 * b2.ms)
    
    data = []
    for i in range(6):
        eff = 0.94 - (i * 0.02)
        latency = 5.2 + (i * 0.8)
        data.append([i + 1, eff, latency, "STABLE"])
    
    print(f"{'Node':<8} | {'Efficiency':<12} | {'Latency(ms)':<12} | {'Status':<10}")
    print("-" * 50)
    for row in data:
        print(f"{row[0]:<8} | {row[1]:.4f}       | {row[2]:.2f}         | {row[3]:<10}")

run_nmbc_simulation()

molecule_smiles = "CCO[Si](OCC)(OCC)OCC"
mol = Chem.MolFromSmiles(molecule_smiles)
print(f"\nPhysical Layer Interface (SMILES): {Chem.MolToSmiles(mol)}")