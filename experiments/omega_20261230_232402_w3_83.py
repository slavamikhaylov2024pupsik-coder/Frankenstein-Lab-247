import numpy as np
from brian2 import *
import scipy.stats as stats

# Constant physical parameters
EFFICIENCY = 0.85
VAPOR_GRADIENT_ENERGY = 0.5  # mJ/s
BIO_ACTIVITY_GAIN = 0.12
TOTAL_POWER_IN = VAPOR_GRADIENT_ENERGY + BIO_ACTIVITY_GAIN

def validate_system_energy(load_mw):
    # Energy conservation: E_out <= E_in * efficiency
    return (load_mw <= TOTAL_POWER_IN * EFFICIENCY) and (load_mw > 0)

# Spiking node simulation (LIF)
def simulate_neural_nodes():
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - -70*mV) + (I_ext/amp)*ohm)/tau : volt
    I_ext : amp
    '''
    # Using Brian2 to simulate neural dynamics
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.I_ext = 'rand() * 10 * nA'
    run(10*ms)
    return np.mean(G.v)

# Sweep evaluation
results = []
# Generate 6 rows of data
for load in np.linspace(0.1, 0.5, 6):
    valid = validate_system_energy(load)
    v_mean = simulate_neural_nodes()
    results.append([
        round(load, 2),
        EFFICIENCY,
        int(valid),
        round(float(v_mean/mV), 2)
    ])

# Print table header
print(f"{'Load_mW':<10} | {'Efficiency':<10} | {'Valid':<8} | {'Pot_mV':<10}")
print("-" * 45)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<8} | {row[3]:<10}")

# Molecular scaffold interface
carbon_scaffold = "C1=CC=C2C(=C1)C(=O)C3=CC=CC=C3C2=O" 
print(f"\nMolecular Scaffold SMILES: {carbon_scaffold}")

# Verification of efficiency constraint
assert EFFICIENCY < 0.95, "Efficiency exceeds safety threshold"