# Delta-Sigma ADC Simulator for FPGA Implementation

A comprehensive Python-based simulator for evaluating hybrid ΣΔ–TDC (Delta-Sigma Time-to-Digital Converter) architectures for FPGA implementation. This tool helps you choose the optimal architecture by comparing performance metrics, stability, and resource usage.

## Features

### Architectures Supported
- **RC-based ΣΔ** (baseline reference) - 1st, 2nd, 3rd order
- **Hybrid ΣΔ–TDC** - Digital loop filter with TDC quantization
- **Multi-bit ΣΔ** - Enhanced resolution with multi-bit quantizer

### TDC Models
- Configurable bin width (20-200 ps)
- DNL/INL modeling (ideal, random, gradient, parabolic)
- Jitter simulation (1-50 ps RMS)
- Bubble error modeling
- Vernier TDC support

### Decimation Filters
Four filter architectures optimized for different trade-offs:

- **F1: CIC + Halfband** - FPGA-friendly, balanced performance
- **F2: Polyphase FIR** - Highest fidelity, highest resource cost
- **F3: CIC + IIR + FIR** - Compact, non-linear phase
- **F4: All-Halfband** - Simplest for power-of-two OSRs

### Performance Metrics
- **ENOB** (Effective Number of Bits)
- **SNR** (Signal-to-Noise Ratio)
- **SINAD** (Signal-to-Noise-and-Distortion)
- **THD** (Total Harmonic Distortion)
- **SFDR** (Spurious-Free Dynamic Range)
- **Idle tone detection**
- **NTF stability analysis**

### FPGA Resource Estimation
- Multiplier count
- Adder count
- Delay element requirements

## Installation

```bash
# Clone the repository
git clone <repository_url>
cd fpga_adc_simulator

# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

```python
from src.simulator import DeltaSigmaSimulator

# Create simulator
simulator = DeltaSigmaSimulator()

# Run a single simulation
result = simulator.run_single_simulation(
    architecture='Hybrid-TDC',
    order=2,                    # 2nd order loop
    osr=128,                    # Oversampling ratio
    filter_type='F1',           # CIC + Halfband
    input_freq=10e3,            # 10 kHz input
    tdc_config={
        'bin_width_ps': 50.0,
        'dnl_model': 'random',
        'jitter_rms_ps': 5.0
    }
)

print(f"ENOB: {result['ENOB']:.2f} bits")
print(f"SNR: {result['SNR_dB']:.2f} dB")
```

## Running the Complete Simulation Suite

```bash
python main.py
```

This will run all examples and generate:
- Performance comparison plots
- Architecture comparison charts
- TDC non-ideality studies
- Filter comparison analysis
- Full characterization results
- Summary reports

## Example Usage

### 1. Compare Architectures

```python
from src.simulator import DeltaSigmaSimulator

simulator = DeltaSigmaSimulator()

df = simulator.compare_architectures(
    architectures=['RC', 'Hybrid-TDC'],
    orders=[1, 2, 3],
    osrs=[32, 64, 128, 256],
    filter_types=['F1', 'F2', 'F3', 'F4'],
    input_freq=10e3
)

# Results in pandas DataFrame
print(df[['architecture', 'order', 'osr', 'ENOB', 'SNR_dB']].head())
```

### 2. Parameter Sweep

```python
df = simulator.run_parameter_sweep(
    base_config={
        'architecture': 'Hybrid-TDC',
        'order': 2,
        'filter_type': 'F1',
        'input_freq': 10e3
    },
    sweep_params={
        'osr': [16, 32, 64, 128, 256, 512],
        'loop_gain': [0.5, 0.75, 1.0]
    }
)
```

### 3. Full Characterization

```python
results = simulator.run_full_characterization(
    architecture='Hybrid-TDC',
    order=2,
    osr=128,
    filter_type='F1'
)

# Includes:
# - Frequency sweep
# - Amplitude sweep
# - Dither analysis
```

## Simulation Parameters

### Loop Configuration
- `order`: 1, 2, or 3 (loop filter order)
- `osr`: 16-512 (oversampling ratio)
- `loop_gain`: 0.2-1.0 (loop gain K)

### TDC Configuration
```python
tdc_config = {
    'bin_width_ps': 50.0,           # TDC resolution
    'num_taps': 32,                 # Number of delay taps
    'dnl_model': 'random',          # 'ideal', 'random', 'gradient'
    'inl_model': 'parabolic',       # 'ideal', 'random', 'parabolic'
    'jitter_rms_ps': 5.0,          # RMS jitter
    'bubble_probability': 0.01      # Bubble error rate
}
```

### Input Signals
- Sine wave (single tone)
- Two-tone (IMD testing)
- Step response
- DC ramp (INL/DNL)

## Output Files

Running `main.py` generates:

### Plots
- `example1_basic.png` - Single configuration analysis
- `example2_architecture_comparison.png` - Multi-architecture comparison
- `example3_tdc_nonidealities.png` - TDC error analysis
- `example4_filter_comparison.png` - Filter performance vs resources
- `example5_*.png` - Full characterization plots
- `example6_osr_sweep.png` - OSR scaling analysis

### Data Files
- `*.csv` - Simulation results in CSV format
- `simulation_summary_report.txt` - Text summary report

## Understanding the Results

### ENOB vs OSR
Theoretical scaling:
- 1st order: +0.5 bits per 2× OSR
- 2nd order: +1.5 bits per 2× OSR
- 3rd order: +2.5 bits per 2× OSR

### Stability
- NTF peak should be < 3.5 dB for stable operation
- Higher order loops require careful loop gain tuning

### Filter Selection
- **F1**: Best all-around for FPGA (low resources, good performance)
- **F2**: Use when highest spectral purity needed
- **F3**: Most resource-efficient, accept non-linear phase
- **F4**: Simplest, only for power-of-2 OSRs

## Project Structure

```
fpga_adc_simulator/
├── main.py                 # Main simulation script
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── src/
│   ├── __init__.py        # Package initialization
│   ├── modulators.py      # ΣΔ modulator implementations
│   ├── filters.py         # Decimation filter library
│   ├── tdc_models.py      # TDC models with non-idealities
│   ├── signals.py         # Signal generation
│   ├── analysis.py        # Performance metrics
│   ├── simulator.py       # Main simulator class
│   └── plotting.py        # Visualization tools
```

## Dependencies

- `numpy` - Numerical computation
- `scipy` - Signal processing
- `matplotlib` - Plotting
- `pandas` - Data analysis
- `tqdm` - Progress bars

## References

- Sousa et al. (2004) - "Taking advantage of LVDS input buffers to implement sigma-delta AD converters in FPGAs"
- Schreier & Temes - "Understanding Delta-Sigma Data Converters"
- Intel Agilex 5 FPGA Documentation

## License

MIT License

## Contributing

Contributions welcome! Please feel free to submit pull requests or open issues.

## Author

Håkon Liverud

## Acknowledgments

- Delta-sigma theory and algorithms from Richard Schreier's Delta-Sigma Toolbox
- FPGA implementation insights from Intel Agilex 5 documentation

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