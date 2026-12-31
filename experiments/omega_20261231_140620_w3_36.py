import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.optimize import minimize

# Energy conservation constants
EFFICIENCY_LIMIT = 0.949
TEMP_K = 300

def simulate_system(v_input, phonon_damping):
    # E_out = E_in * (1 - damping)
    # Ensure energy conservation: E_out <= E_in
    # Ensure efficiency < 95% (0.95)
    e_in = v_input**2
    e_out = e_in * (1 - phonon_damping)
    
    # Apply efficiency cap
    if (e_out / e_in) > EFFICIENCY_LIMIT:
        e_out = e_in * EFFICIENCY_LIMIT
        
    return e_out

def run_physics_sweep():
    inputs = np.linspace(1.0, 10.0, 6)
    damping = 0.06
    
    # Header
    print(f"{'Input_V':>10} | {'E_In':>10} | {'E_Out':>10} | {'Eff':>10}")
    print("-" * 50)
    
    # Data rows
    for v in inputs:
        e_in = v**2
        e_out = simulate_system(v, damping)
        eff = e_out / e_in
        print(f"{v:10.2f} | {e_in:10.2f} | {e_out:10.2f} | {eff:10.4f}")

# Molecule definition
mol = Chem.MolFromSmiles("O=[Ti]=O")

# Spiking node simulation
# Using a local scope to avoid global namespace conflicts
def run_brian_simulation():
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v) + 10*mV)/tau : volt
    '''
    group = NeuronGroup(1, eqs, threshold='v > 5*mV', reset='v = 0*mV', method='exact')
    run(1*ms)

# Execution
run_brian_simulation()
run_physics_sweep()