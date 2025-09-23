# Delta-Sigma ADC Simulator

A minimal, high-performance delta-sigma ADC simulator for architecture evaluation and FPGA implementation analysis.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the simulator
python main.py
```

## Core Features

- **Realistic Delta-Sigma Architectures**: Sousa RC, VCO-TDC, and hybrid implementations
- **Bandwidth-Aware OSR Sweeping**: OSR = fs/(2×BW) with practical decimation ratios  
- **Comprehensive Architecture Scoring**: 21-metric scoreboard with thesis-focused weights
- **FPGA Resource Estimation**: Logic elements, DSP blocks, memory usage
- **Coherent Test Signals**: Coprime k selection for accurate SNDR measurement

## Project Structure

```
├── main.py                    # Main simulation script
├── src/                       # Core simulation modules
│   ├── __init__.py           # Package initialization
│   ├── core.py               # Signal processing, analysis, decimation
│   ├── architectures.py      # Delta-sigma architectures 
│   ├── architecture_scoreboard.py  # Multi-criteria evaluation
│   └── fixed_point.py        # Fixed-point arithmetic
├── activate.sh               # Virtual environment activation
├── requirements.txt          # Minimal dependencies
└── venv/                     # Virtual environment
```

## Key Results

- **SNDR Performance**: Bandwidth-aware realistic performance targets
- **Resource Usage**: FPGA-optimized implementations with accurate cost estimates
- **Architecture Comparison**: Multi-criteria scoring for different thesis focuses

## Theory-Based Validation

The simulator includes theoretical ENOB calculations and realistic performance targets:
- First-order ΣΔ: 55-65 dB SNDR practical range at OSR=1024
- Bandwidth-aware OSR selection instead of arbitrary computational limits
- Proper degradation modeling for continuous-time implementations