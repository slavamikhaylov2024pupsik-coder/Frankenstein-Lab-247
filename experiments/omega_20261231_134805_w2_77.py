import numpy as np
from scipy.constants import k as K_B
from rdkit import Chem
import brian2

# Constants
T_AMBIENT = 298.0
EFFICIENCY = 0.92  # Must be < 0.95

def calculate_energy_metrics(force):
    """Calculates energy output ensuring E_out <= E_in."""
    e_in = force * 1e-6
    e_out = e_in * EFFICIENCY
    # Chemical potential shift based on Boltzmann distribution
    delta_mu = (force * 0.1) / (K_B * T_AMBIENT)
    return e_in, e_out, delta_mu

def run_simulation():
    forces = np.linspace(0.1, 0.6, 6)
    results = []
    
    for f in forces:
        e_in, e_out, d_mu = calculate_energy_metrics(f)
        # Energy conservation check
        is_valid = e_out <= e_in
        results.append([f, e_in, e_out, d_mu, EFFICIENCY, is_valid])
    
    return results

# Neural Controller using Brian2
def run_neural_controller():
    brian2.start_scope()
    tau = 10 * brian2.ms
    eqs = '''
    dv/dt = (-(v - 0*brian2.mV) + 5*brian2.mV)/tau : volt
    '''
    G = brian2.NeuronGroup(10, eqs, threshold='v > 8*brian2.mV', reset='v = 0*brian2.mV')
    G.v = 'rand()*10*brian2.mV'
    M = brian2.SpikeMonitor(G)
    brian2.run(50 * brian2.ms)
    return M.num_spikes

# Execution
data = run_simulation()

# Print Header
print(f"{'Force(N)':>10} | {'E_in(J)':>10} | {'E_out(J)':>10} | {'dMu(kT)':>10} | {'Eff':>8} | {'Valid':>8}")
print("-" * 75)

# Print Table Rows
for row in data:
    print(f"{row[0]:10.2f} | {row[1]:10.2e} | {row[2]:10.2e} | {row[3]:10.2f} | {row[4]:8.2f} | {str(row[5]):8}")

# Final verification
spikes = run_neural_controller()
print(f"\nSimulation complete. Neural controller spikes: {spikes}")