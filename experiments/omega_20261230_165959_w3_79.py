import numpy as np
import scipy.integrate as integrate

# Physics: Energy conservation E_out <= E_in * efficiency
efficiency = 0.92
input_energy_joules = np.linspace(1.0, 10.0, 6)
output_energy = input_energy_joules * efficiency

def simulate_stability():
    # Sweep table generation using scipy for numerical integration check
    print("Input(J) | Efficiency | Output(J) | Stability_Index")
    print("-" * 50)
    
    stability_metrics = []
    for i in range(len(input_energy_joules)):
        # Use scipy to integrate a simple decay function representing signal drift
        res, _ = integrate.quad(lambda t: np.exp(-0.1 * t), 0, i + 1)
        
        # Noise injection simulating electrode degradation
        noise = np.random.normal(0, 0.05 * i)
        out = output_energy[i] + noise
        
        # Enforce strict energy conservation E_out <= E_in
        if out > input_energy_joules[i]:
            out = input_energy_joules[i] * efficiency
            
        stab = np.exp(-abs(out - output_energy[i])) * res
        stability_metrics.append(stab)
        
        print(f"{input_energy_joules[i]:8.2f} | {efficiency:10.2f} | {out:9.2f} | {stab:15.4f}")

    return stability_metrics

if __name__ == "__main__":
    simulate_stability()