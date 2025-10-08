#!/usr/bin/env python3
"""
Quick test script to verify the simulator is working correctly.
Run this after installation to ensure all components are functional.
"""

import sys
import numpy as np

def test_imports():
    """Test that all required packages can be imported."""
    print("Testing imports...")
    try:
        import numpy
        import scipy
        import matplotlib
        import pandas
        import tqdm
        print("✓ All required packages imported successfully")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        print("\nPlease install missing packages:")
        print("  pip install -r requirements.txt")
        return False


def test_modules():
    """Test that all simulator modules can be imported."""
    print("\nTesting simulator modules...")
    try:
        from src.modulators import create_modulator, DeltaSigmaModulator
        from src.filters import create_filter_chain, CICFilter
        from src.tdc_models import TDCModel
        from src.signals import generate_sine
        from src.analysis import analyze_spectrum
        from src.simulator import DeltaSigmaSimulator
        from src.plotting import plot_spectrum
        print("✓ All simulator modules imported successfully")
        return True
    except ImportError as e:
        print(f"✗ Module import error: {e}")
        return False


def test_basic_simulation():
    """Run a quick basic simulation to verify functionality."""
    print("\nTesting basic simulation...")
    try:
        from src.simulator import DeltaSigmaSimulator
        from src.tdc_models import TDCModel
        
        # Create simulator
        simulator = DeltaSigmaSimulator()
        
        # Run minimal simulation (short duration for speed)
        result = simulator.run_single_simulation(
            architecture='Hybrid-TDC',
            order=2,
            osr=64,
            filter_type='F1',
            input_freq=10e3,
            input_amplitude_dbfs=-6.0,
            tdc_config={
                'bin_width_ps': 50.0,
                'dnl_model': 'ideal',
                'jitter_rms_ps': 0.0
            },
            simulation_time=0.002  # Very short for quick test
        )
        
        # Check that we got reasonable results
        assert 'ENOB' in result, "Missing ENOB in results"
        assert 'SNR_dB' in result, "Missing SNR in results"
        assert result['ENOB'] > 0, "ENOB should be positive"
        assert result['ENOB'] < 20, "ENOB suspiciously high"
        
        print(f"✓ Basic simulation completed successfully")
        print(f"  ENOB: {result['ENOB']:.2f} bits")
        print(f"  SNR: {result['SNR_dB']:.2f} dB")
        print(f"  SINAD: {result['SINAD_dB']:.2f} dB")
        
        return True
        
    except Exception as e:
        print(f"✗ Simulation error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_signal_generation():
    """Test signal generation utilities."""
    print("\nTesting signal generation...")
    try:
        from src.signals import generate_sine, generate_two_tone, generate_step
        
        # Test sine generation
        signal = generate_sine(1e3, 100e3, 0.001)
        assert len(signal) == 100, "Signal length incorrect"
        assert np.max(np.abs(signal)) <= 1.0, "Signal amplitude too large"
        
        # Test two-tone
        signal = generate_two_tone(1e3, 2e3, 100e3, 0.001)
        assert len(signal) > 0, "Two-tone generation failed"
        
        # Test step
        signal, idx = generate_step(100e3, 0.001)
        assert len(signal) > 0, "Step generation failed"
        
        print("✓ Signal generation tests passed")
        return True
        
    except Exception as e:
        print(f"✗ Signal generation error: {e}")
        return False


def test_tdc_model():
    """Test TDC models."""
    print("\nTesting TDC models...")
    try:
        from src.tdc_models import TDCModel, VernieTDC
        
        # Test basic TDC
        tdc = TDCModel(
            num_taps=32,
            bin_width_ps=50.0,
            dnl_model='ideal',
            jitter_rms_ps=0.0
        )
        
        # Test quantization
        input_signal = np.array([0.0, 0.5, -0.5, 1.0, -1.0])
        output = tdc.quantize(input_signal)
        assert len(output) == len(input_signal), "TDC output length mismatch"
        
        # Test Vernier TDC
        vernier = VernieTDC(
            fast_delay_ps=50.0,
            slow_delay_ps=55.0,
            num_stages=32
        )
        output = vernier.quantize(input_signal)
        
        print("✓ TDC model tests passed")
        return True
        
    except Exception as e:
        print(f"✗ TDC model error: {e}")
        return False


def test_filters():
    """Test filter implementations."""
    print("\nTesting filter implementations...")
    try:
        from src.filters import (
            CICFilter, HalfbandFIR, PolyphaseFIR, 
            EllipticIIR, create_filter_chain
        )
        
        # Test CIC filter
        cic = CICFilter(decimation_factor=32, order=3)
        test_signal = np.random.randn(1000)
        output = cic.filter(test_signal)
        assert len(output) > 0, "CIC filter failed"
        
        # Test halfband
        hb = HalfbandFIR(decimation_factor=2)
        output = hb.filter(test_signal)
        assert len(output) > 0, "Halfband filter failed"
        
        # Test filter chain creation
        chain = create_filter_chain('F1', 64, 1e6)
        assert chain.total_decimation == 64, "Filter chain decimation incorrect"
        
        print("✓ Filter implementation tests passed")
        return True
        
    except Exception as e:
        print(f"✗ Filter error: {e}")
        return False


def test_analysis():
    """Test analysis functions."""
    print("\nTesting analysis functions...")
    try:
        from src.analysis import (
            calculate_enob, calculate_snr, calculate_sinad,
            calculate_thd, calculate_sfdr, analyze_spectrum
        )
        from src.signals import generate_sine
        
        # Generate test signal
        fs = 100e3
        f_in = 1e3
        signal = generate_sine(f_in, fs, 0.01, amplitude_dbfs=-6.0)
        
        # Analyze
        result = analyze_spectrum(signal, f_in, fs)
        
        assert 'ENOB' in result, "Missing ENOB"
        assert 'SNR_dB' in result, "Missing SNR"
        assert result['ENOB'] > 0, "ENOB should be positive"
        
        print("✓ Analysis function tests passed")
        return True
        
    except Exception as e:
        print(f"✗ Analysis error: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 70)
    print("Delta-Sigma ADC Simulator - Component Tests")
    print("=" * 70)
    
    tests = [
        ("Package Imports", test_imports),
        ("Module Imports", test_modules),
        ("Signal Generation", test_signal_generation),
        ("TDC Models", test_tdc_model),
        ("Filters", test_filters),
        ("Analysis Functions", test_analysis),
        ("Basic Simulation", test_basic_simulation),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n✗ Unexpected error in {name}: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:8} {name}")
    
    total_tests = len(results)
    passed_tests = sum(1 for _, result in results if result)
    
    print("=" * 70)
    print(f"Total: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("\n✓ All tests passed! The simulator is ready to use.")
        print("\nRun 'python main.py' to execute the full simulation suite.")
        return 0
    else:
        print(f"\n✗ {total_tests - passed_tests} test(s) failed.")
        print("Please check the error messages above and ensure all dependencies are installed.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
