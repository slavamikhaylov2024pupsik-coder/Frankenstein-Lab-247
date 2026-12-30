import numpy as np
import brian2
from brian2 import NeuronGroup, run, ms
from rdkit import Chem
from scipy.constants import k

# Constants for Energy conservation
E_IN_JOULES = 1.0
EFFICIENCY = 0.92  # Must be < 0.95
dt = 0.1 * ms

def run_simulation():
    # Integrate-and-fire model
    tau = 10 * ms
    eqs = '''
    dv/dt = (I_thermal - v)/tau : 1
    I_thermal : 1
    '''
    # Initialize group
    G = NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0', method='euler')
    
    # Thermal gradient simulation
    temps = np.linspace(300, 800, 6)
    results = []
    
    for i, T in enumerate(temps):
        # Energy conservation: E_out <= E_in * Efficiency
        # Thermal energy scaled to normalized current
        E_thermal = (k * T) / 1e-21 
        I_val = min(E_thermal * EFFICIENCY, E_IN_JOULES * EFFICIENCY)
        
        G.I_thermal = I_val
        run(10 * ms)
        
        # Collect state variables
        results.append([T, I_val, float(G.v[0]), float(G.v[1]), float(G.v[2]), float(G.v[3])])
        
    return results

# Print header
print(f"{'Temp(K)':<10} | {'I_therm':<10} | {'V0':<8} | {'V1':<8} | {'V2':<8} | {'V3':<8}")
print("-" * 65)

# Execute and print 6-row table
sweep_data = run_simulation()
for row in sweep_data:
    print(f"{row[0]:<10.1f} | {row[1]:<10.4f} | {row[2]:<8.4f} | {row[3]:<8.4f} | {row[4]:<8.4f} | {row[5]:<8.4f}")

# Molecule representation
perovskite_smiles = "[CH3NH3+].[CH3NH3+].[CH3NH3+].[I-].[I-].[I-].[I-].[I-].[I-].[I-].[I-].[I-].[Bi+3].[Bi+3]"
mol = Chem.MolFromSmiles(perovskite_smiles.replace('.', ''))
print(f"\nConstructed Molecule SMILES: {perovskite_smiles}")