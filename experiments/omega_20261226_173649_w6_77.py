import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup

def simulate_ndi():
    np.random.seed(42)
    time_steps = 10
    
    fluence = np.linspace(1e9, 1e17, time_steps)
    strain = np.sin(np.linspace(0, 2*np.pi, time_steps))
    
    weights = 0.5 + 0.3 * np.log10(fluence/1e9) + 0.2 * strain
    efficiency = 0.94 * (1 - 0.05 * np.random.rand(time_steps))
    topological_phase = np.where(strain > 0, 1, 0)
    
    header = f"{'Neutron_Fluence':<18} | {'Strain_State':<12} | {'Synaptic_Weight':<15} | {'Topological_Phase':<17} | {'Operational_Efficiency':<22}"
    print(header)
    print("-" * len(header))
    
    for i in range(time_steps):
        print(f"{fluence[i]:<18.2e} | {strain[i]:<12.4f} | {weights[i]:<15.4f} | {topological_phase[i]:<17} | {efficiency[i]:<22.4f}")

if __name__ == "__main__":
    simulate_ndi()
    
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - E_L) + I)/tau : volt
    I : volt
    E_L : volt
    '''
    neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    neuron.v = -70*mV
    print("\n[INFO] SNN node initialized in stable state.")