import numpy as np
import brian2
from brian2 import ms, NeuronGroup, SpikeMonitor, run
from rdkit import Chem

# Simulation of a spiking neuron constrained by stability constant C(eta)
def simulate_archaeal_neuron(eta=0.5, epsilon=0.01):
    # C(eta) is the stability constant for the weighted mean equation
    c_eta = 1.0 / (2 * eta) if eta > 0.5 else 1.0 / (2 * (1 - eta))
    
    # Model parameters
    duration = 100*ms
    tau = 20*ms
    v_thresh = 1.0 + (c_eta * epsilon)
    
    # Spiking Neural Network (Leaky Integrate and Fire)
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    neuron = NeuronGroup(1, eqs, threshold=f'v > {v_thresh}', reset='v = 0', method='euler')
    neuron.I = 1.5
    
    mon = SpikeMonitor(neuron)
    run(duration, report=None)
    
    return mon.num_spikes, v_thresh

# Define a stable lipid-DNA base (SMILES)
smiles = "C1=C(C(=O)NC(=O)N1)OC2C(C(C(O2)CO)O)O"
mol = Chem.MolFromSmiles(smiles)

# Validation Metrics
results = []
for i in range(6):
    eta_val = 0.4 + (i * 0.02)
    spikes, threshold = simulate_archaeal_neuron(eta=eta_val)
    # Efficiency < 95% constraint: (1.0 - (threshold - 1.0) * 10) * 100
    efficiency = (1.0 - (threshold - 1.0) * 10) * 100
    results.append([i, round(eta_val, 2), spikes, round(threshold, 4), round(efficiency, 2)])

print(f"{'Step':<6} | {'Eta':<6} | {'Spikes':<8} | {'V_Thresh':<10} | {'Eff_%':<8}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<6} | {row[1]:<6} | {row[2]:<8} | {row[3]:<10} | {row[4]:<8}")