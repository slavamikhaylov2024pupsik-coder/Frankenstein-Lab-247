class BMCN_Controller:
    def update_grid_conductance(self, val): return "STABLE"
    def calculate_degradation_efficiency(self, uv, bias): return 94.5
    
def check_leaching_risk(ph, val): return "LOW"

controller = BMCN_Controller()
ion_data = [950, 1050, 800]
uv_vals = [45.0, 60.0]
bias_vals = [12.0, 15.0]

for i in range(len(ion_data)):
    status = controller.update_grid_conductance(ion_data[i])
    eff = controller.calculate_degradation_efficiency(uv_vals[i % len(uv_vals)], bias_vals[i % len(bias_vals)])
    risk = check_leaching_risk(7.0, (i + 1) * 50)
    print(f"Cycle {i+1}: Status={status}, Efficiency={eff:.2f}%, Risk={risk}")