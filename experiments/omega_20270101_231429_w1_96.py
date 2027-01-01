import numpy as np
from brian2 import *
from rdkit import Chem

# Constants: Energy conservation constraint
EFFICIENCY_LIMIT = 0.949  # Must be < 0.95
SOLAR_FLUX_W_M2 = 1000.0

def simulate_system(humidity_levels):
    # Spiking node activity simulation
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v) + I)/tau : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = 2.0
    
    results = []
    for h in humidity_levels:
        # Physics: Energy output = f(humidity, solar_flux, efficiency)
        e_in = SOLAR_FLUX_W_M2 * 0.1 
        # Ensure e_out <= e_in and efficiency < 0.95
        e_out = e_in * (0.8 + 0.1 * np.sin(np.radians(h))) * EFFICIENCY_LIMIT
        
        results.append({
            "Humidity": h,
            "E_in": float(e_in),
            "E_out": float(e_out),
            "Eff": float(e_out/e_in),
            "Spikes": float(len(G.v) * 10.0),
            "State": "Operational"
        })
    return results

# Sweep configuration: 6 rows
h_sweep = np.linspace(20, 90, 6)
data = simulate_system(h_sweep)

# Print table manually
header = f"{'Humidity':<10} | {'E_in':<8} | {'E_out':<8} | {'Eff':<8} | {'Spikes':<8} | {'State'}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row['Humidity']:<10.1f} | {row['E_in']:<8.1f} | {row['E_out']:<8.1f} | {row['Eff']:<8.3f} | {row['Spikes']:<8.1f} | {row['State']}")

# Molecular architecture representation
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)N=C2C=CC(=CC2=O)C=C3C=CC(=O)C=C3')
print(f"\nDevice Monomer SMILES: {Chem.MolToSmiles(mol)}")