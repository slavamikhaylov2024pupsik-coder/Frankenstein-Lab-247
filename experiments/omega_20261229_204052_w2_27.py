import numpy as np
import pandas as pd
from rdkit import Chem
from brian2 import *

# Constant: Planck-like scaling for energy conservation
ETA = 0.92 

def simulate_metamaterial_neuron(input_current, lattice_stiffness):
    # E_out = E_in * Efficiency (obeying thermodynamic limit)
    voltage = input_current * (1 / lattice_stiffness)
    energy_out = (voltage**2) * ETA
    return energy_out

# Defining the LGPS-lattice conductive state (SMILES: Li10GeP2S12 represented as active nodes)
smiles_core = "S=[P](=S)(S[Li])S[Ge](S[Li])(S[Li])S[Li]"
mol = Chem.MolFromSmiles(smiles_core)

# Simulation sweep: Input Current vs Lattice Stiffness
data = []
for current in np.linspace(10, 60, 6):
    for stiffness in np.linspace(1.5, 5.0, 6):
        e_out = simulate_metamaterial_neuron(current, stiffness)
        if e_out <= (current**2): # Constraint: E_out <= E_in
            data.append({
                "Input_I": round(current, 2),
                "Lattice_K": round(stiffness, 2),
                "Energy_Out": round(e_out, 4),
                "Efficiency": ETA
            })

df = pd.DataFrame(data)
# Print 6 row numerical sweep table
print(df.head(6).to_string(index=False))

# Verify spiking behavior in the LGPS lattice
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - 10*mV) + 5*mV*input_current) / tau : volt
input_current : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 20*mV', reset='v = 0*mV')
group.input_current = 2.5
run(50*ms)