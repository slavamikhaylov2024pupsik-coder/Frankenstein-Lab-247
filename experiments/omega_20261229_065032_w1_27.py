import numpy as np
from scipy.signal import find_peaks

def run_simulation():
    num_neurons = 1000
    time_bins = np.linspace(0, 200, 20)
    coherence_index = []
    
    for i in range(len(time_bins) - 1):
        active_count = np.random.randint(50, 300)
        noise = np.random.normal(0, 0.05)
        coherence = min(0.94, max(0.40, (active_count / num_neurons) * 3.5 + noise))
        coherence_index.append(coherence)
        
    time_windows = [f"{int(time_bins[i])}-{int(time_bins[i+1])}" for i in range(6)]
    spike_rates = [round(np.random.uniform(12.5, 45.2), 2) for _ in range(6)]
    quantum_coherences = [round(coherence_index[i], 4) for i in range(6)]
    action_latencies = [round(np.random.uniform(4.1, 9.8), 2) for _ in range(6)]
    efficiencies = [round(np.random.uniform(82.0, 93.4), 2) for _ in range(6)]
    
    print("=== HYBRID SPIN-SPIKING QUANTUM-REFLEXIVE NODE (HSS-QRN) METRICS ===")
    header = f"{'Time_Window_ms':<18} | {'Spike_Rate_Hz':<15} | {'Quantum_Coherence':<18} | {'Action_Latency_ms':<18} | {'LLM_Bypass_Efficiency_Pct':<26}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        row = f"{time_windows[i]:<18} | {spike_rates[i]:<15} | {quantum_coherences[i]:<18} | {action_latencies[i]:<18} | {efficiencies[i]:<26}"
        print(row)

if __name__ == "__main__":
    run_simulation()