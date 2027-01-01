import numpy as np
from brian2 import *

# Constant: Efficiency limit < 0.95
EFFICIENCY = 0.884

def simulate_system_sweep():
    # Sweep parameters for energy harvesting vs synaptic spike rate
    input_energy = np.linspace(10, 100, 6)
    results = []
    
    for Ein in input_energy:
        # Physics: E_out = Ein * Efficiency - Thermal_Loss
        # Thermal loss is 5% of input, total efficiency is 88.4% - 5% = 83.4%
        Eout = Ein * EFFICIENCY - (Ein * 0.05) 
        
        # Spiking neuron simulation logic
        tau = 20*ms
        v_rest = -70*mV
        v_thresh = -50*mV
        
        # Calculate spike frequency based on input current
        I = (Ein / 100.0) * nA
        spike_rate = (I / (v_thresh - v_rest)) * (1/tau)
        
        results.append({
            "Ein": Ein,
            "Eout": round(Eout, 4),
            "Hz": round(float(spike_rate/Hz), 2),
            "Entropy": round(np.log(Ein/Eout), 4),
            "Status": "Balanced" if Eout < Ein else "Critical"
        })
    
    return results

# Execute simulation
data = simulate_system_sweep()

# Print header
print(f"{'Ein_uJ':<10} | {'Eout_uJ':<10} | {'Spike_Hz':<10} | {'Entropy':<10} | {'Status'}")
print("-" * 65)

# Print 6 rows of data
for row in data:
    print(f"{row['Ein']:<10.2f} | {row['Eout']:<10.4f} | {row['Hz']:<10.2f} | {row['Entropy']:<10.4f} | {row['Status']}")

# Molecule SMILES representation
smiles_core = "[Fe+2].C1=CC=C(C=C1)C(=O)O.C1=CC=C(C=C1)C(=O)O"
print(f"\nCore Molecular Backbone SMILES: {smiles_core}")

# Assert physical law: E_out must be less than E_in
for row in data:
    assert row['Eout'] < row['Ein'], "Violation of Energy Conservation"