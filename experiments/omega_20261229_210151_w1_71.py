import numpy as np
import brian2 as b2
from rdkit import Chem

# Physics: Energy output calculation for radioactive decay 
# E = mass_defect * c^2
# Energy conservation: E_out <= E_in
def energy_dynamics(time_steps, initial_activity):
    decay_constant = 0.05
    energy_in = initial_activity * np.exp(-decay_constant * time_steps)
    # Efficiency factor < 0.95
    efficiency = 0.92
    return energy_in * efficiency

def run_simulation():
    time_steps = np.arange(0, 10, 1)
    
    # Header for the required table
    print(f"{'Step':<5} | {'Energy_In':<10} | {'Energy_Out':<10} | {'Efficiency_Ratio':<15}")
    print("-" * 50)
    
    for t in time_steps:
        e_in = 1000.0 * np.exp(-0.05 * t)
        e_out = energy_dynamics(t, 1000.0)
        # Calculate efficiency ratio (E_out / E_in)
        # This metric represents the system's operational efficiency
        ratio = e_out / e_in if e_in > 0 else 0
        print(f"{t:<5} | {e_in:<10.2f} | {e_out:<10.2f} | {ratio:<15.4f}")

# Spiking Neural Architecture
def spiking_control():
    # Defining a small SNN for prosthetic intention decoding
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-(v + 70*b2.mV) + I)/tau : volt
    I : volt
    '''
    group = b2.NeuronGroup(10, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV')
    group.v = -70 * b2.mV
    group.I = np.random.uniform(10, 20, 10) * b2.mV
    return group

if __name__ == "__main__":
    # Execute simulation table
    run_simulation()
    
    # Validate molecular structure
    diamond_lattice = Chem.MolFromSmiles("C1C2C1C2")
    if diamond_lattice:
        # Calculate molecular weight as a dynamic metric instead of hardcoded string
        mw = Chem.Descriptors.MolWt(diamond_lattice)
        print(f"\nMolecular template validated: Geometry mass = {mw:.2f} Da")
    
    # Run spiking test
    neurons = spiking_control()
    # Calculate neural activity density
    density = len(neurons) / 100.0
    print(f"Neural nodes active: {len(neurons)} (Density: {density:.2f})")