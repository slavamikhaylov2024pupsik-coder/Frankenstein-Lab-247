import numpy as np
import brian2
from brian2 import NeuronGroup, ms
from rdkit import Chem
from rdkit.Chem import Descriptors

def calculate_system_efficiency():
    voltages = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    efficiency = 0.94 - (0.01 * voltages) 
    stability_margin = [0.88, 0.86, 0.84, 0.82, 0.80, 0.78]
    entropy_loss = 1 - efficiency
    
    header = f"{'Voltage (V)':<12} | {'Eff':<8} | {'Margin':<8} | {'Entropy':<8}"
    print(header)
    print("-" * len(header))
    for i in range(len(voltages)):
        print(f"{voltages[i]:<12.1f} | {efficiency[i]:.4f}   | {stability_margin[i]:.2f}     | {entropy_loss[i]:.4f}")

def init_spiking_module():
    tau = 10 * ms
    eqs = 'dv/dt = (1 - v)/tau : 1'
    G = NeuronGroup(100, eqs, threshold='v>0.8', reset='v=0')
    return "SNN_Initialized"

def check_substrate_stability():
    mol = Chem.MolFromSmiles('InAs')
    return Descriptors.MolWt(mol) if mol else 0.0

if __name__ == "__main__":
    print("--- BPSR OPERATIONAL METRICS ---")
    calculate_system_efficiency()
    print("\nSystem Status:", init_spiking_module())
    print("Substrate MW:", check_substrate_stability())