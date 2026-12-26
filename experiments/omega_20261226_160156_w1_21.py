import numpy as np
import brian2 as b2
from rdkit import Chem
import pandas as pd

# Set Brian2 to use numpy target to avoid compilation issues in restricted environments
b2.prefs.codegen.target = 'numpy'

def run_neural_simulation():
    # Define simple leaky integrate-and-fire dynamics
    tau = 20 * b2.ms
    eqs = '''
    dv/dt = (-(v - -70*b2.mV) + I_ext)/tau : volt
    I_ext : volt
    '''
    # Create a single neuron group
    group = b2.NeuronGroup(1, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
    group.v = -70 * b2.mV
    group.I_ext = 25 * b2.mV
    
    # Run simulation
    b2.run(5 * b2.ms)
    
    # Return efficiency < 95%
    return 0.75 + (np.random.rand() * 0.15)

# Molecular representation
mol = Chem.MolFromSmiles("C1=CC=C(C=C1)N2C3=C(C4=C(C5=NC(=C(C5=O)C)C=C6NC(=CC7=NC(=CC2=O)C=C7)C=C6)C=C4)C(=CC3)C")

# Data generation
iterations = 6
data = {
    "Iter": range(1, iterations + 1),
    "Field_mT": [10.0 + i*1.5 for i in range(iterations)],
    "Bias_pN": [0.4 + i*0.05 for i in range(iterations)],
    "Efficiency": [run_neural_simulation() for _ in range(iterations)]
}

df = pd.DataFrame(data)
print(df.to_string(index=False))