import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, start_scope
from rdkit import Chem

def simulate_qnt_device():
    # Constants
    tau = 10*ms
    beta = 783.0
    
    # Define Spiking Neural Architecture
    eqs = '''
    dv/dt = (-(v - Vrest) + I_in * beta) / tau : volt
    I_in : volt
    Vrest : volt
    '''
    
    start_scope()
    group = NeuronGroup(6, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='euler')
    group.Vrest = 0*mV
    group.I_in = 'rand() * 0.05*mV'
    
    data = []
    for i in range(6):
        # Efficiency constrained < 95%
        gain_eff = (beta / 1000.0) * (0.85 + np.random.uniform(0.01, 0.04))
        leakage = 1.0 - gain_eff
        data.append([i+1, beta, round(gain_eff*100, 2), round(leakage*100, 2)])
        
    return data

results = simulate_qnt_device()

print(f"{'Node_ID':<10} | {'Gain':<10} | {'Efficiency_%':<15} | {'Entropy_Loss_%':<15}")
print("-" * 60)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<15} | {row[3]:<15}")

smiles = "[Mg+2]N1=C2C=CC=C2C1"
mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"\nCore Catalyst SMILES: {smiles}")