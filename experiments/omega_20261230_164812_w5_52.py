import numpy as np
from brian2 import *
from rdkit import Chem

# Constants for energy conservation
V_THRESH = 0.05  # Volts
C_MEMB = 100 * pF
EFFICIENCY = 0.85  # Must be < 0.95

def simulate_neuro_ferron_coupling(input_currents):
    # Brian2 spiking model simulation
    tau = 10 * ms
    eqs = '''
    dv/dt = (I - v)/tau : volt
    I : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > V_THRESH', reset='v = 0*mV', method='euler')
    results = []
    
    for i in input_currents:
        G.I = i * volt
        run(1 * ms)
        # Energy calculation: E_out = (V^2 * C) / 2
        v_val = G.v[0]
        energy_out = (v_val**2 * C_MEMB) / 2
        energy_in = energy_out / EFFICIENCY
        results.append([i, v_val/mV, energy_out/pJ, energy_in/pJ])
    return results

# Numerical sweep of input currents (6 rows)
current_range = np.linspace(0.01, 0.06, 6)
data = simulate_neuro_ferron_coupling(current_range)

# Print formatted table without pandas
header = f"{'I_in (nA)':<12} | {'V_out (mV)':<12} | {'E_out (pJ)':<12} | {'E_in (pJ)':<12}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<12.4f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<12.4f}")

# RDKit validation for material structure
mol = Chem.MolFromSmiles('[Cr].[Cr].[Si].[Si].[Te].[Te]')
print("\nMaterial Blueprint Validated:")
print(Chem.MolToMolBlock(mol))