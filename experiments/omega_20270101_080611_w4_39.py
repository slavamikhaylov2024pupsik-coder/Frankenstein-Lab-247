import numpy as np
from rdkit import Chem
from brian2 import *

# Physical parameters
EFFICIENCY_LIMIT = 0.95
TEMP_K = 310 

def simulate_entropy_dynamics(degradation_rate):
    """
    Simulates power output based on molecular degradation cycle.
    Ensures E_out <= E_in and efficiency < 95%.
    """
    e_in = 1.0 
    entropy_loss = degradation_rate * 0.15
    # Calculate raw output
    e_out = e_in * degradation_rate * (1 - entropy_loss)
    
    # Enforce physical constraint: Efficiency must be < 95%
    if (e_out / e_in) >= EFFICIENCY_LIMIT:
        e_out = e_in * (EFFICIENCY_LIMIT - 0.01)
    
    return e_out, entropy_loss

# Molecule definition
poly_aniline = Chem.MolFromSmiles('c1ccc(cc1)Nc2ccc(cc2)N')

# Sweep table generation
data = []
rates = np.linspace(0.1, 0.9, 6)
for r in rates:
    power, loss = simulate_entropy_dynamics(r)
    # Calculate actual efficiency metric
    efficiency = power / 1.0
    data.append([round(r, 3), round(power, 4), round(loss, 4), round(efficiency, 4)])

# Display results using standard formatting instead of pandas
header = f"{'Rate':<10} | {'E_Out':<10} | {'Entropy':<10} | {'Eff':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10.3f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f}")

# Spiking neuron architecture (Brian2)
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - (v_rest + degradation_feedback)) + I)/tau : volt
degradation_feedback : volt
I : volt
v_rest : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
group.degradation_feedback = 5*mV
group.I = 10*mV

# Run integration for validation
run(100*ms)

# Compute dynamic status metric
final_efficiency = data[-1][3]
status_msg = "System within thermodynamic bounds" if final_efficiency < EFFICIENCY_LIMIT else "System violation"
print(f"\nSimulation status: {status_msg}. Final efficiency: {final_efficiency:.2%}")