# Delta-Sigma ADC Simulator - Clean Project Structure

## 📁 Project Organization

```
Script/
├── main.py                              # Main simulation script
├── README.md                           # Project documentation
├── requirements.txt                    # Core dependencies
├── requirements-dev.txt               # Development dependencies
├── activate.sh                        # Virtual environment activation
├── .gitignore                         # Git ignore patterns
├── ARCHITECTURE_SCOREBOARD_SUMMARY.md # Results summary
├── realistic_deltasigma_analysis.png  # Latest analysis plot
│
├── src/                               # Core implementation
│   ├── __init__.py                    # Package initialization
│   ├── core.py                        # Core simulation functions
│   ├── architectures.py               # Architecture implementations
│   ├── fixed_point.py                 # Fixed-point arithmetic
│   ├── decimator_validation.py        # Decimation validation
│   └── architecture_scoreboard.py     # Architecture comparison
│
├── tests/                             # Unit tests
│   ├── test_unit.py                   # Main unit tests
│   ├── test_decimator_validation.py   # Decimation filter tests
│   ├── test_fixed_point_implementation.py # Fixed-point tests
│   ├── test_phase_noise_fix.py        # Phase noise validation
│   ├── test_realistic_comparator_unit.py # Comparator tests
│   ├── test_realistic_comparators.py  # Advanced comparator tests
│   └── test_realistic_rc_integrator.py # RC integrator tests
│
├── examples/                          # Demo scripts and examples
│   ├── demo_architecture_scoreboard.py # Architecture comparison demo
│   ├── demo_loop_delay.py             # Loop delay demonstration
│   ├── demo_major_fixes.py            # Major fixes demonstration
│   ├── demo_realistic_comparators.py  # Comparator demo
│   ├── demo_realistic_rc_design.py    # RC design demonstration
│   ├── demo_sanity_check_fix.py       # Sanity check fixes
│   ├── demo_tradeoff_fix.py           # Trade-off analysis
│   ├── demo_v2t_methods.py            # V2T conversion methods
│   ├── debug_fixed_point.py           # Fixed-point debugging
│   ├── debug_two_stage.py             # Two-stage debugging
│   ├── validation_demo.py             # Validation demonstrations
│   └── advanced/                      # Advanced examples
│       └── decimator_validation.py    # Advanced decimation validation
│
├── venv/                              # Virtual environment (preserved)
└── .github/                           # GitHub configuration
```

## 🎯 Key Features

### Core Modules (`src/`)
- **SimulationConfig**: Centralized configuration management
- **DeltaSigmaModulator**: Base class for all architectures
- **SousaFirstOrderRC**: Traditional RC-based delta-sigma
- **TDCDeltaSigma**: Time-to-digital converter based
- **HybridTDCDeltaSigma**: Hybrid TDC implementation
- **FixedPoint**: Complete fixed-point arithmetic system
- **CICDecimator**: Efficient decimation filtering

### Test Suite (`tests/`)
- Comprehensive unit tests for all components
- Performance validation (SNDR, ENOB, SFDR, THD)
- Repeatability testing with RNG seeds
- Architecture-specific validation
- Fixed-point arithmetic verification

### Examples (`examples/`)
- Ready-to-run demonstration scripts
- Debugging utilities
- Performance comparison tools
- Advanced usage examples

## 🚀 Usage

### Quick Start
```bash
# Activate environment
source activate.sh

# Run main analysis
python main.py

# Run specific examples
python examples/demo_architecture_scoreboard.py

# Run tests
python -m pytest tests/ -v
```

### Key Capabilities
- ✅ Multiple architecture comparison
- ✅ Realistic noise modeling
- ✅ Fixed-point implementation
- ✅ Comprehensive SNDR analysis
- ✅ Robustness testing
- ✅ Clean, maintainable codebase

## 📊 Recent Fixes Applied
1. **Project Structure**: Organized into logical directories
2. **Parameter Consistency**: Fixed TDC external component counting
3. **Jitter Sensitivity**: Corrected dimensional analysis (ps/LSB)
4. **FixedPoint.quantize()**: Simplified and unified implementation
5. **Parameter Aliases**: TDC phase noise compatibility
6. **SousaFirstOrderRC**: Fixed parameter naming (excess_loop_delay)

The project is now clean, well-organized, and fully functional with all core features preserved.
