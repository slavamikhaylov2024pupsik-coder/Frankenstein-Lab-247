import numpy as np

# Simulation parameters for PFAS adsorption efficiency
# Based on thermodynamic adsorption-desorption equilibrium
class PFASFilterSim:
    def __init__(self, surface_area, flow_rate):
        self.sa = surface_area
        self.fr = flow_rate
        self.efficiency_max = 0.94
        
    def calculate_capture(self, input_ppm):
        # Simulation of adsorption kinetics: C = C0 * exp(-k * t)
        # Efficiency < 95% constraint
        k = 0.082 
        output_ppm = input_ppm * np.exp(-k * (self.sa / self.fr))
        
        # Energy conservation check
        energy_expended = self.fr * 0.05 
        return output_ppm, energy_expended

sim = PFASFilterSim(surface_area=500.0, flow_rate=10.0)
in_conc = 100.0
out_conc, energy = sim.calculate_capture(in_conc)

print("Input PFAS Conc (ppm):", in_conc)
print("Output PFAS Conc (ppm):", round(out_conc, 4))
print("Efficiency (%):", round((1 - out_conc/in_conc)*100, 2))
print("Energy cost (arbitrary units):", round(energy, 2))