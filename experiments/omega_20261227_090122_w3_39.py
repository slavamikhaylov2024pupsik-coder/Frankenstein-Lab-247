import numpy as np
from brian2 import prefs, NeuronGroup, Synapses, run, ms, mV, Hz

# Disable Brian2 code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

def simulate_bioreactor_efficiency(n_samples=6):
    np.random.seed(42)
    concentrations = np.linspace(10, 100, n_samples)
    
    # Efficiency calculation (limited by mass transfer resistance)
    k = 0.025
    entropy_noise = np.random.uniform(0.02, 0.05, n_samples)
    efficiencies = (1 - np.exp(-k * concentrations)) * (1 - entropy_noise)
    
    # Structural specs
    data = {
        "Concentration_mg_L": concentrations.round(2),
        "Flux_rate_ml_min": (concentrations * 0.45).round(2),
        "Voltage_Control_V": (0.5 + 0.01 * concentrations).round(2),
        "Neural_Spike_Freq_Hz": (20 + concentrations * 0.8).round(1),
        "System_Efficiency": (efficiencies * 94.0).round(2)
    }
    
    # Print table
    header = f"{'Conc(mg/L)':<12} | {'Flux(ml/min)':<12} | {'Volt(V)':<8} | {'Freq(Hz)':<8} | {'Eff(%)':<8}"
    print(header)
    print("-" * len(header))
    for i in range(n_samples):
        print(f"{data['Concentration_mg_L'][i]:<12.2f} | {data['Flux_rate_ml_min'][i]:<12.2f} | {data['Voltage_Control_V'][i]:<8.2f} | {data['Neural_Spike_Freq_Hz'][i]:<8.1f} | {data['System_Efficiency'][i]:<8.2f}")

# Minimal Brian2 integration to verify environment
def run_minimal_spike():
    G = NeuronGroup(1, 'dv/dt = -v/ms : 1')
    run(1*ms)

if __name__ == "__main__":
    run_minimal_spike()
    print(f"Core Mechanism SMILES: O1CCOC1c2cc3sc(cc3s2)")
    print("-" * 60)
    simulate_bioreactor_efficiency()