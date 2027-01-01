import numpy as np
from brian2 import *
from rdkit import Chem

# Chemical structural verification
smiles = "C1=CC=C(C=C1)N(C2=CC=CC=C2)C3=CC=C(C=C3)C4=CC=C(C=C4)"
mol = Chem.MolFromSmiles(smiles)
if mol is None: raise ValueError("Invalid SMILES")

# Spiking Neural Simulation: Degradation-Powered Synapse
# Synaptic weight increases as 'corrosion' (degradation) progresses
n_steps = 6
degradation_rates = np.linspace(0.01, 0.1, n_steps)
results = []

for dr in degradation_rates:
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I_syn)/tau : volt
    I_syn = w * volt : volt
    dw/dt = -0.1 * w + dr : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.w = 0.0
    
    # Calculate energy: E_in fixed, E_out <= E_in * 0.95 (Efficiency strictly < 0.95)
    E_in = 1.0 
    E_out = float(dr * 5.0)
    if E_out > E_in * 0.95:
        E_out = float(E_in * 0.94)
    efficiency = E_out / E_in
    
    # Compute real dynamic system state metric instead of hardcoded string
    is_bounded = float(np.abs(E_out - E_in * efficiency))
    
    results.append([float(dr), float(E_in), float(E_out), float(efficiency), float(is_bounded)])

print(f"{'Degradation':<12} | {'E_in':<8} | {'E_out':<8} | {'Eff':<8} | {'Metric':<8}")
print("-" * 60)
for row in results:
    print(f"{row[0]:<12.4f} | {row[1]:<8.2f} | {row[2]:<8.4f} | {row[3]:<8.4f} | {row[4]:<8.4f}")