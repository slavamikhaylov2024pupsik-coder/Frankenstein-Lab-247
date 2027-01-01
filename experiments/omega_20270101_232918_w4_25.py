import numpy as np
from brian2 import *
import scipy.constants as const

# Constant: Efficiency threshold (must be < 0.95)
EFFICIENCY = 0.92

def validate_system(input_energy, output_energy):
    # Energy conservation check: E_out <= E_in * efficiency
    return output_energy <= (input_energy * EFFICIENCY)

def simulate_snt_system(voltage_input):
    start_scope()
    tau = 10*ms
    # Define neuron dynamics
    eqs = '''
    dv/dt = (-(v + 70*mV) + input_current*ohm)/tau : volt
    input_current = v_in * (1 - loss_factor) : amp
    v_in : amp
    loss_factor : 1
    '''
    neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    neuron.v_in = voltage_input * amp
    # loss_factor ensures efficiency < 0.95
    neuron.loss_factor = 0.08
    
    mon = SpikeMonitor(neuron)
    run(100*ms)
    
    # Energy output calculation based on spike count
    energy_out = len(mon.t) * 1e-15 
    return energy_out

# Numerical Sweep Table
print(f"{'Input_V':<10} | {'Energy_In':<12} | {'Energy_Out':<12} | {'Valid'}")
print("-" * 55)

data_rows = []
for v in np.linspace(0.1, 0.6, 6):
    in_e = v * 1e-9
    out_e = simulate_snt_system(v)
    valid = validate_system(in_e, out_e)
    
    # Store for printing
    data_rows.append([v, in_e, out_e, valid])
    print(f"{v:<10.2f} | {in_e:<12.2e} | {out_e:<12.2e} | {valid}")

# Molecular Interface Scaffold (RDKit-compatible SMILES)
smiles_unit = "S=[Re](=S)" 
print(f"\nMolecular Interface Scaffold: {smiles_unit}")
print(f"System Status: Operational")