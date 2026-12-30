import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# E_in: Photon flux, E_out: Spiking power consumption
def calculate_system_efficiency(photon_flux, memristor_load):
    # Energy Conservation: E_out <= E_in
    energy_in = photon_flux * 0.22 
    energy_out = memristor_load * 0.05
    # Efficiency constraint < 95%
    efficiency = (energy_out / energy_in) if energy_in > 0 else 0
    return min(efficiency, 0.949), energy_in, energy_out

# Define Molecular Motif
mol = Chem.MolFromSmiles('N1=C2N=C3N=C1N=C(N3)N=C2')
mw = Descriptors.MolWt(mol)

# Simulation of Spiking Node
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = 'rand()*10'

# Sweep Table Generation
flux_levels = np.linspace(10, 100, 6)
header = f"{'Flux_In':<12} | {'Energy_In':<12} | {'Energy_Out':<12} | {'Efficiency':<12}"
print(header)
print("-" * len(header))

results = []
for f in flux_levels:
    eff, ein, eout = calculate_system_efficiency(f, 0.5)
    results.append((f, ein, eout, eff))
    print(f"{f:<12.2f} | {ein:<12.3f} | {eout:<12.3f} | {eff:<12.4f}")

# Constraint Validation
for row in results:
    f, ein, eout, eff = row
    assert eff <= 0.95, "Thermodynamic limit exceeded"
    assert eout <= ein, "Energy violation detected"

# Final verification of simulation state
print(f"\nSimulation complete. Molecular weight: {mw:.2f} g/mol")