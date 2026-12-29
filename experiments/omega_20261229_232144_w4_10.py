import numpy as np
import scipy.integrate
import sympy

# Physics constants for Stress-Coupled Oxidation Memory
# E_in: Input electrical potential, E_out: Synaptic potential
class SynapticDegradationModel:
    def __init__(self, oxidation_rate=0.012, recovery_factor=0.005):
        self.ox_rate = oxidation_rate
        self.rec_factor = recovery_factor
        self.degradation = 0.1  # Initial state [0, 1]

    def compute_step(self, input_signal):
        # E_out <= E_in constraint enforced via degradation-modulated attenuation
        efficiency = 0.88 
        self.degradation += (input_signal * self.ox_rate) - self.rec_factor
        self.degradation = np.clip(self.degradation, 0.01, 0.99)
        output = input_signal * efficiency * (1.0 - self.degradation)
        return output, self.degradation

def validate_system():
    model = SynapticDegradationModel()
    print("Input | Degradation | Output | Efficiency")
    print("-" * 42)
    
    sweep = np.linspace(1.0, 5.0, 6)
    for s in sweep:
        out, deg = model.compute_step(s)
        eff = (out / s) * 100
        print(f"{s:.2f}  | {deg:.4f}      | {out:.4f} | {eff:.2f}%")

def run_scipy_simulation():
    # Using scipy to solve differential equation for degradation state dynamically
    def decay_func(y, t, p):
        return -p * y
    t = np.linspace(0, 1, 6)
    solution = scipy.integrate.odeint(decay_func, 1.0, t, args=(0.1,))
    print("\nTime  | State Vector Integration")
    print("-" * 30)
    for i in range(len(t)):
        print(f"{t[i]:.2f}  | {solution[i][0]:.6f}")

if __name__ == "__main__":
    validate_system()
    run_scipy_simulation()