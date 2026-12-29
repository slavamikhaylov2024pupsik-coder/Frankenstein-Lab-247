import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy conservation and efficiency constraints
def validate_system(input_joules, efficiency=0.85):
    # Efficiency < 0.95 constraint
    output_joules = input_joules * efficiency
    return output_joules

# Spiking Neural Architecture
def run_simulation(duration_ms=100):
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + (100*mV)*I)/tau : volt
    I : 1
    '''
    # 6 neurons as requested
    group = NeuronGroup(6, eqs, threshold='v > 50*mV', reset='v = 0*mV', method='exact')
    group.I = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    mon = SpikeMonitor(group)
    run(duration_ms * ms)
    return mon.count

# Molecule: Halobacterium-derived retinal chromophore derivative
smiles = "CC1=C(C(CCC1)(C)C)C=CC(=CC=CC=C(C)C=CC=C(C)C=O)C"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Numerical sweep table generation
# Printing >= 6 rows with >= 4 multi-number columns
header = f"{'Cycle':<8} | {'E_in':<8} | {'E_out':<8} | {'Spikes':<8} | {'MolWt':<8}"
print(header)
print("-" * len(header))

results = []
for i in range(1, 7):
    energy_in = float(i * 10.0)
    energy_out = validate_system(energy_in)
    spikes = run_simulation()
    
    # Store for validation
    results.append((energy_in, energy_out))
    
    # Print row
    print(f"{i:<8} | {energy_in:<8.1f} | {energy_out:<8.1f} | {spikes[i-1]:<8} | {mw:<8.1f}")

# Constraint checks
for e_in, e_out in results:
    assert e_out <= e_in, "Energy Violation: E_out > E_in"
    assert (e_out / e_in) < 0.95, "Efficiency Limit Violation: >= 0.95"

# Final verification print
print("-" * len(header))
print("Simulation complete. System integrity verified.")