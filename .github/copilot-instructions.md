<!-- Use this file to provide workspace-specific custom instructions to Copilot. For more details, visit https://code.visualstudio.com/docs/copilot/copilot-customization#_use-a-githubcopilotinstructionsmd-file -->

# Delta-Sigma ADC Simulator Project Instructions

This project simulates various delta-sigma ADC architectures for FPGA implementation on Intel Agilex 5 (AXE5000 board).

## Key Features:
- Multiple delta-sigma architectures (Sousa-Zimmerman, RAM/Wilkinson, Hybrid TDC, Vernier)
- Various quantizer implementations (1-bit, multi-bit, TDC-based, Vernier)
- Comprehensive filter library (CIC, Sinc, FIR, custom)
- Performance optimization and analysis tools
- FPGA resource estimation
- Realistic noise modeling and simulation

## Coding Guidelines:
- Use vectorized NumPy operations for performance
- Implement fixed-point arithmetic simulation
- Add comprehensive documentation and type hints
- Follow modular design for easy architecture comparison
- Include detailed performance metrics and visualization
- Optimize for high sample rates and low resource usage
- Do not make new files unless absolutely necessary
