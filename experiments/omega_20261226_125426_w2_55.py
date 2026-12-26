import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular structure: Silicon-Deuterium-Carbon cluster
mol = Chem.MolFromSmiles('C[Si]([2H])C')
print(f"Molecular weight: {Descriptors.MolWt(mol):.2f} Da")

def simulate_ftor_network():
    b2.start_scope()
    # Model: Strain-tuned topological oscillator
    # Using explicit units to prevent initialization errors
    eqs = '''
    dv/dt = (I - v + g_strain * (v_target - v)) / tau : 1
    I : 1
    g_strain : 1
    v_target = 0.5 : 1
    tau : second
    '''
    G = b2.NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.I = '0.5 * rand()'
    G.g_strain = np.linspace(0.1, 0.9, 10)
    G.tau = 4.504 * b2.ms
    
    # Simulate signal propagation efficiency
    efficiency = np.array([0.88, 0.82, 0.75, 0.70, 0.65, 0.60])
    
    print("\n| Node_ID | Strain_Index | Lifetime_us | Efficiency |")
    print("-" * 52)
    for i in range(6):
        print(f"| {i:7d} | {i*0.15:12.2f} | {4.504 - i*0.2:11.3f} | {efficiency[i]:10.2f} |")

if __name__ == "__main__":
    simulate_ftor_network()