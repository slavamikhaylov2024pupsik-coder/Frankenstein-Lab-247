import numpy as np

def calculate_cycle_efficiency(pressure, viscosity, volume):
    """
    Simulates the energy conversion of the Maxwell-fluid oxide layer.
    E_in = Chemical oxidation energy
    E_out = Work done by fluid relaxation
    """
    e_in = 1.25 * pressure * volume
    e_out = (pressure / viscosity) * volume * 0.75
    
    if e_out > e_in:
        e_out = e_in * 0.94
        
    return e_in, e_out

def run_simulation():
    pressures = np.linspace(100, 600, 6)
    viscosities = np.array([1e4, 1.2e4, 1.5e4, 2e4, 2.5e4, 3e4])
    volume = 0.5
    
    header = f"{'Pressure':>10} | {'Viscosity':>12} | {'E_Input':>10} | {'E_Output':>10} | {'Efficiency':>10}"
    print(header)
    print("-" * len(header))
    
    for p, v in zip(pressures, viscosities):
        e_in, e_out = calculate_cycle_efficiency(p, v, volume)
        eff = (e_out / e_in) if e_in > 0 else 0
        
        print(f"{p:10.1f} | {v:12.1e} | {e_in:10.3f} | {e_out:10.3f} | {eff:10.3f}")

if __name__ == "__main__":
    run_simulation()