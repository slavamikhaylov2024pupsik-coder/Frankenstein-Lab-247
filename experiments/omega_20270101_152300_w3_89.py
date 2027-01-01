import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Context (Nicotine Simulation)
smiles = "CN1CCC[C@H]1c2cccnc2"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol) # 162.23 g/mol

# 2. Spiking Node Parametrization
# Energy-constrained spiking dynamics
def simulate_node_dynamics(chemical_input_flux, duration=100*ms):
    tau = 10*ms
    # E_out = V * I * dt. Constraint: E_out < 0.95 * E_in
    eqs = '''
    dv/dt = (-(v + 70*mV) + (input_current * chemical_factor)) / tau : volt
    input_current : amp
    chemical_factor : 1
    '''
    # Simplified simulation sweep
    results = []
    for flux in chemical_input_flux:
        v_mem = -70*mV
        energy_in = flux * 0.1 # Joule equivalent
        v_mem += flux * 0.05 * mV
        energy_out = (v_mem**2) * 0.01 
        
        if energy_out < 0.95 * energy_in:
            status = "STABLE"
        else:
            status = "CRITICAL"
        results.append((flux, float(v_mem/mV), float(energy_out), status))
    return results

flux_sweep = np.linspace(1.0, 6.0, 6)
data = simulate_node_dynamics(flux_sweep)

print(f"{'Flux_In':<10} | {'V_Mem':<10} | {'E_Out':<10} | {'Status'}")
print("-" * 45)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.6f} | {row[3]}")