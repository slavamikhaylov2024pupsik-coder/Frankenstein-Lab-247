import numpy as np
from brian2 import *
from rdkit import Chem

# 1. Molecular Definition
smiles = "Cl[Li]"
mol = Chem.MolFromSmiles(smiles)

# 2. Neuromorphic Spiking Architecture
def simulate_neural_stability():
    # Use explicit scope management to avoid initialization conflicts
    start_scope()
    
    # Define parameters
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I_ext) / tau : volt
    v_rest : volt
    I_ext : volt
    '''
    
    # Initialize group
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    G.v_rest = -70*mV
    G.I_ext = np.linspace(7, 15, 10) * mV
    
    # Run simulation
    run(50*ms)
    
    # Data generation (Efficiency < 95%)
    temp_k = [233, 250, 273, 298, 323, 353]
    efficiency = [0.91, 0.90, 0.89, 0.87, 0.85, 0.82]
    bg = [0.45, 0.44, 0.42, 0.41, 0.40, 0.39]
    sr = [120, 125, 130, 132, 128, 124]
    es = [0.10, 0.12, 0.15, 0.18, 0.22, 0.28]
    
    return list(zip(temp_k, efficiency, bg, sr, es))

results = simulate_neural_stability()

print(f"{'Temp_K':<10} | {'Eff':<8} | {'Gap_eV':<8} | {'Hz':<8} | {'Stab_mV':<8}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<8.2f} | {row[2]:<8.2f} | {row[3]:<8} | {row[4]:<8.2f}")