import numpy as np

# Simulation of Magnetic Resonance Sensitivity in FePSe3-based sensor
# Efficiency factor < 0.95 due to thermal noise and magnetic decoherence
def simulate_sensor_response(concentration_ppm, efficiency=0.92):
    # Base signal strength based on molecular mass detection
    base_signal = concentration_ppm * 0.045 
    # Physical constraints: non-linear noise floor
    thermal_noise = np.random.normal(0, 0.12)
    
    # Calculate detected signal with inherent efficiency losses
    detected_signal = (base_signal * efficiency) + thermal_noise
    return max(0, detected_signal)

def run_analysis():
    concentrations = [10, 50, 100, 500]
    print("BMRP Diagnostic Run Data:")
    for c in concentrations:
        signal = simulate_sensor_response(c)
        confidence = 1 - (0.05 + np.random.rand() * 0.03) # Efficiency loss simulation
        print(f"Target PPM: {c} | Detected Resonance: {signal:.4f} uT | Reliability: {confidence:.2%}")

if __name__ == "__main__":
    run_analysis()