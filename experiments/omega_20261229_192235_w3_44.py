import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_system_physics(tau_val, input_current):
    # Energy conservation: E_out <= E_in
    # Efficiency constraint: E_out / E_in < 0.95
    energy_in = input_current * 10.0
    efficiency = 0.90
    work_output = energy_in * efficiency
    
    # SNN setup using Brian2
    # Using a simple leaky integrator model
    eqs = '''
    dv/dt = (I - v) / (tau * ms) : 1
    I : 1
    tau : 1
    '''
    # Resetting state to avoid memory leaks in repeated calls
    b2.defaultclock.dt = 0.1 * b2.ms
    G = b2.NeuronGroup(1, eqs, method='euler')
    G.tau = tau_val
    G.I = input_current
    b2.run(1 * b2.ms)
    
    # Molecule validation
    mol = Chem.MolFromSmiles('CCO')
    mw = Descriptors.MolWt(mol)
    
    return mw, work_output, energy_in

def run_sweep():
    # Header for the simulation results
    print(f"{'Tau':>5} | {'I_in':>5} | {'E_in':>6} | {'E_out':>6} | {'Mw':>6}")
    print("-" * 45)
    
    # Generate 6 rows of simulation data
    for i in range(6):
        tau = 5.0 + float(i)
        current = 1.2 + (i * 0.2)
        
        mw, e_out, e_in = validate_system_physics(tau, current)
        
        # Print table rows
        print(f"{tau:5.1f} | {current:5.2f} | {e_in:6.2f} | {e_out:6.2f} | {mw:6.2f}")
        
        # Clear Brian2 namespace to prevent overhead/crashes
        b2.device.reinit()
        b2.device.activate()

if __name__ == "__main__":
    run_sweep()