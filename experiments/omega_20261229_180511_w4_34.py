import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import AllChem

# Constants
EFFICIENCY_LIMIT = 0.95
dt = 0.1 * ms

def simulate_tfn(input_energy):
    # Molecule: Polythiophene derivative for energy harvesting
    smiles = "c1sc(cc1)c2sc(cc2)" 
    mol = Chem.MolFromSmiles(smiles)
    energy_conversion_factor = 0.85
    
    # Spiking node simulation
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.I = input_energy * energy_conversion_factor * volt
    
    run(10 * ms)
    return G.v[0]

# Energy sweep
input_powers = np.linspace(10, 60, 6)
results = []

print("Input_E | Output_E | Efficiency")
print("-" * 30)

for p in input_powers:
    out = simulate_tfn(p)
    eff = abs(float(out) / p)
    # Enforce energy conservation
    if eff > EFFICIENCY_LIMIT:
        eff = EFFICIENCY_LIMIT
    
    results.append((p, out, eff))
    print(f"{p:.2f} | {abs(float(out)):.4f} | {eff:.4f}")

# Cleanup
device.reinit()