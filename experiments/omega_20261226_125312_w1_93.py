import numpy as np

# Simulated physical parameters for Cu-Ligand Photothermal-to-Spike Conversion
def simulate_neural_device(n_electrodes=15, efficiency=0.82):
    # Efficiency < 95% due to thermal leakage and signal quantization noise
    header = f"{'Channel':<10} | {'Voltage_mV':<12} | {'Spike_Hz':<10} | {'Thermal_Loss':<14} | {'Status':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_electrodes):
        voltage_peak = np.random.uniform(0.5, 1.2) * efficiency
        spike_rate = voltage_peak * 100 
        thermal_loss = round((1 - efficiency) * 0.5, 3)
        status = "Active" if spike_rate > 50 else "Idle"
        
        print(f"{i+1:<10} | {round(voltage_peak, 3):<12} | {round(spike_rate, 2):<10} | {thermal_loss:<14} | {status:<8}")

# Run simulation
simulate_neural_device()

# Formula for the core Cu-Ligand complex
# Cu2+ coordination with organic ligand (simplified)
complex_smiles = "[Cu+2].[O-]C(=O)c1ccccc1"
print(f"\nCore Molecule SMILES: {complex_smiles}")