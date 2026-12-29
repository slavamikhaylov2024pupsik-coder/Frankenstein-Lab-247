import numpy as np
from brian2 import *

# Simulation of a spiking neuron receiving inputs from degrading polymer surface
# E_in: energy from environmental stressors (photooxidation)
# E_out: energy released by degradation powering the sensor
# Efficiency constraint: E_out/E_in < 0.95

def simulate_system(degradation_rate):
    start_scope()
    
    # Physics: degradation releases potential energy proportional to surface area increase
    # Interface reactivity (IR) increases with degradation
    E_in = 1.0  # Normalized environmental energy input
    efficiency = 0.92  # Must be < 0.95
    E_out = E_in * efficiency * (1 - np.exp(-degradation_rate))
    
    # Neuron model: LIF (Leaky Integrate and Fire)
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - E_out * volt) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.I = 5*mV
    
    # Run simulation
    M = StateMonitor(G, 'v', record=True)
    run(100*ms)
    
    return M.v[0] * 1000, E_out

print(f"{'Rate':<10} | {'Voltage (mV)':<15} | {'E_out (J)':<10}")
print("-" * 40)

rates = np.linspace(0.1, 1.0, 6)
for r in rates:
    v_out, e_out = simulate_system(r)
    print(f"{r:<10.2f} | {v_out:<15.4f} | {e_out:<10.4f}")

# RDKit validation of degradation-sensitive SMILES (Polymer fragment)
from rdkit import Chem
from rdkit.Chem import Descriptors

# Example: PET oligomer undergoing chain scission
mol = Chem.MolFromSmiles("O=C(O)c1ccc(C(=O)OCCC(=O)c2ccc(C(=O)O)cc2)cc1")
mw = Descriptors.MolWt(mol)
print(f"\nTarget Molecule Weight: {mw:.2f}")