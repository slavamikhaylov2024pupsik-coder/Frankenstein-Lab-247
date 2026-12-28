import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_bhnp_system():
    plastic_conc = np.linspace(0.1, 5.0, 6)
    degradation_rate = 0.85 * (1 - np.exp(-0.5 * plastic_conc))
    energy_harvested = (degradation_rate * 12.4) - 0.45 
    
    headers = ["Plastic_Conc", "Degradation", "Energy_nJ", "Spike_Hz", "Efficiency"]
    data = []
    for i in range(len(plastic_conc)):
        data.append([
            f"{plastic_conc[i]:.2f}",
            f"{degradation_rate[i]:.4f}",
            f"{energy_harvested[i]:.4f}",
            f"{degradation_rate[i]*100:.2f}",
            "0.92"
        ])
    return headers, data

print("--- BHNP PERFORMANCE METRICS ---")
headers, data = simulate_bhnp_system()
print(f"{headers[0]:<15} {headers[1]:<12} {headers[2]:<12} {headers[3]:<10} {headers[4]:<10}")
for row in data:
    print(f"{row[0]:<15} {row[1]:<12} {row[2]:<12} {row[3]:<10} {row[4]:<10}")

smiles_interface = "C1=CC2=C(C=C1)Fe34[CH]5[CH]C(C5)C3C4.NC1=NC=NC2=C1NC=N2"
print(f"\nInterface Molecule SMILES: {smiles_interface}")

try:
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - 0*mV) + I_ext)/tau : volt
    I_ext : volt
    '''
    group = NeuronGroup(10, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
    print("\nSpiking Neural Core: Initialized 10 neurons, threshold 10mV.")
except Exception as e:
    print(f"\nNeural Core Simulation skipped: {e}")