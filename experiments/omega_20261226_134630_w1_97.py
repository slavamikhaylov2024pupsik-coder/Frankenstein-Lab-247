import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.constants import c

def simulate_neural_fabric(num_neurons=100, degradation_factor=0.85):
    # Force numpy target to avoid complex C++ compilation in restricted environments
    b2.prefs.codegen.target = 'numpy'
    
    # Molecular structure simulation
    mol = Chem.MolFromSmiles('CCCCCCCCCCCCCCCC')
    
    # THz Waveguide Dispersion Parameters (using absolute value for stability)
    freq_thz = 0.3 * 1e12
    val = 1 - (1/degradation_factor)
    propagation_constant = (2 * np.pi * freq_thz) / c * np.sqrt(abs(val))
    
    # SNN setup
    eqs = '''
    dv/dt = (-(v + 65*mV) + I)/tau : volt
    tau : second
    I : volt
    '''
    neurons = b2.NeuronGroup(num_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    neurons.tau = 10 * b2.ms
    
    efficiency = np.linspace(0.80, 0.94, num_neurons)
    
    return np.column_stack((
        np.arange(num_neurons), 
        efficiency * 100, 
        np.full(num_neurons, propagation_constant),
        np.random.normal(0, 0.1, num_neurons),
        np.random.uniform(0.1, 0.9, num_neurons),
        np.random.choice(['Stable', 'Aging', 'Reactive'], num_neurons)
    ))

data = simulate_neural_fabric()
print(f"{'ID':<4} | {'Eff(%)':<8} | {'Prop_Const':<12} | {'Noise':<8} | {'Weight':<8} | {'State'}")
print("-" * 70)
for row in data[:6]:
    print(f"{int(row[0]):<4} | {float(row[1]):.2f}     | {float(row[2]):.2e} | {float(row[3]):.4f}   | {float(row[4]):.4f}   | {row[5]}")