import numpy as np
import brian2 as b2
from rdkit import Chem

# Initialize molecule: Atropine derivative
mol = Chem.MolFromSmiles('CN1[C@H]2CC[C@@H]1[C@@H](C[C@@H]2OC(=O)[C@H](CO)C3=CC=CC=C3)OC')

def calculate_flux(emg_input):
    """
    Calculates chemical flux with strict energy conservation.
    Efficiency is capped at 94% (0.94 < 0.95).
    """
    energy_in = 1.0
    efficiency = 0.94
    # E_out = E_in * efficiency
    # Flux is proportional to input, constrained by energy limits
    flux = min(emg_input * 0.1, energy_in * efficiency)
    return flux

# Simulation parameters
emg_levels = np.linspace(0, 5, 6)
spike_gain = 0.2

print(f"{'EMG_Input':>10} | {'Spike_Rate':>12} | {'Flux_Out':>12} | {'Efficiency':>12}")
print("-" * 55)

for val in emg_levels:
    spike_rate = val * spike_gain
    flux = calculate_flux(spike_rate)
    eff = (flux / 1.0) * 100
    print(f"{val:10.2f} | {spike_rate:12.2f} | {flux:12.4f} | {eff:11.2f}%")

# Brian2 architecture: Using a clean scope to avoid import conflicts
def run_neural_simulation():
    b2.start_scope()
    tau = 10 * b2.ms
    # Define simple leaky integrate-and-fire dynamics
    eqs = '''
    dv/dt = (-v + 10*b2.mV)/tau : volt
    '''
    group = b2.NeuronGroup(1, eqs, threshold='v > 8*b2.mV', reset='v = 0*b2.mV', method='exact')
    group.v = 0*b2.mV
    b2.run(10 * b2.ms)
    return True

run_neural_simulation()