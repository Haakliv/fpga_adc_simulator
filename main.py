#!/usr/bin/env python3
"""
Delta-Sigma ADC Simulator - Main Script
========================================

This simulator evaluates hybrid ΣΔ–TDC architectures for FPGA implementation.

Features:
- Multiple architectures: RC-based (baseline), Hybrid TDC, Multi-bit
- Loop orders: 1st, 2nd, 3rd
- OSR sweep: 16 to 512
- Filter chains: F1 (CIC+HB), F2 (Polyphase), F3 (CIC+IIR), F4 (All-HB)
- TDC non-idealities: DNL, INL, jitter, bubbles
- Performance metrics: ENOB, SNR, SINAD, THD, SFDR
- FPGA resource estimation
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from src.simulator import DeltaSigmaSimulator, create_example_configurations
from src.tdc_models import TDCModel
from src.plotting import (
    plot_performance_summary,
    plot_architecture_comparison, 
    plot_enob_vs_osr,
    plot_snr_vs_frequency,
    create_summary_report,
    save_results
)


def run_basic_example():
    """Run a basic single configuration example."""
    print("=" * 80)
    print("EXAMPLE 1: Basic Single Configuration")
    print("=" * 80)
    
    simulator = DeltaSigmaSimulator()
    
    # Run a single simulation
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
        simulation_time=0.01
    )
    
    # Print results
    print(f"\nResults:")
    print(f"  ENOB: {result['ENOB']:.2f} bits")
    print(f"  SNR: {result['SNR_dB']:.2f} dB")
    print(f"  SINAD: {result['SINAD_dB']:.2f} dB")
    print(f"  THD: {result['THD_dB']:.2f} dB")
    print(f"  SFDR: {result['SFDR_dB']:.2f} dB")
    print(f"  NTF Peak: {result['stability']['ntf_peak_db']:.2f} dB")
    print(f"  Stable: {result['stability']['is_stable']}")
    
    # Plot
    fig = plot_performance_summary(result, "Hybrid TDC - 2nd Order, OSR=64")
    plt.savefig('example1_basic.png', dpi=150, bbox_inches='tight')
    print("\nPlot saved as 'example1_basic.png'")
    plt.close()
    
    return result


def run_architecture_comparison():
    """Compare different architectures."""
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Architecture Comparison")
    print("=" * 80)
    
    simulator = DeltaSigmaSimulator()
    
    # Compare architectures
    df = simulator.compare_architectures(
        architectures=['RC', 'Hybrid-TDC'],
        orders=[1, 2, 3],
        osrs=[32, 64, 128, 256],
        filter_types=['F1', 'F2'],
        input_freq=10e3,
        input_amplitude_dbfs=-6.0,
        tdc_config={
            'bin_width_ps': 50.0,
            'dnl_model': 'ideal',
            'jitter_rms_ps': 0.0
        }
    )
    
    # Print summary statistics
    print("\nSummary by Architecture:")
    print(df.groupby('architecture')[['ENOB', 'SNR_dB', 'SFDR_dB']].mean())
    
    print("\nSummary by Loop Order:")
    print(df.groupby('order')[['ENOB', 'SNR_dB', 'SFDR_dB']].mean())
    
    # Create comparison plots
    fig = plot_architecture_comparison(df)
    plt.savefig('example2_architecture_comparison.png', dpi=150, bbox_inches='tight')
    print("\nPlot saved as 'example2_architecture_comparison.png'")
    plt.close()
    
    # Save results
    save_results(df, 'architecture_comparison_results.csv')
    
    return df


def run_tdc_nonidealities_study():
    """Study effect of TDC non-idealities."""
    print("\n" + "=" * 80)
    print("EXAMPLE 3: TDC Non-Idealities Study")
    print("=" * 80)
    
    simulator = DeltaSigmaSimulator()
    
    # Test different TDC configurations
    tdc_configs = {
        'Ideal': {
            'bin_width_ps': 50.0,
            'dnl_model': 'ideal',
            'jitter_rms_ps': 0.0,
            'bubble_probability': 0.0
        },
        'Random DNL': {
            'bin_width_ps': 50.0,
            'dnl_model': 'random',
            'jitter_rms_ps': 0.0,
            'bubble_probability': 0.0
        },
        'Gradient DNL': {
            'bin_width_ps': 50.0,
            'dnl_model': 'gradient',
            'jitter_rms_ps': 0.0,
            'bubble_probability': 0.0
        },
        'Jitter 10ps': {
            'bin_width_ps': 50.0,
            'dnl_model': 'ideal',
            'jitter_rms_ps': 10.0,
            'bubble_probability': 0.0
        },
        'Jitter 50ps': {
            'bin_width_ps': 50.0,
            'dnl_model': 'ideal',
            'jitter_rms_ps': 50.0,
            'bubble_probability': 0.0
        },
        'Bubbles 1%': {
            'bin_width_ps': 50.0,
            'dnl_model': 'ideal',
            'jitter_rms_ps': 0.0,
            'bubble_probability': 0.01
        }
    }
    
    results = []
    for name, config in tdc_configs.items():
        result = simulator.run_single_simulation(
            architecture='Hybrid-TDC',
            order=2,
            osr=128,
            filter_type='F1',
            input_freq=10e3,
            tdc_config=config,
            simulation_time=0.01
        )
        result['tdc_type'] = name
        results.append(result)
    
    # Print comparison
    print("\nTDC Configuration Comparison:")
    print(f"{'Configuration':<15} {'ENOB':>8} {'SNR':>8} {'SFDR':>8} {'THD':>8}")
    print("-" * 50)
    for r in results:
        print(f"{r['tdc_type']:<15} {r['ENOB']:>8.2f} {r['SNR_dB']:>8.2f} {r['SFDR_dB']:>8.2f} {r['THD_dB']:>8.2f}")
    
    # Plot ENOB comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    names = [r['tdc_type'] for r in results]
    enobs = [r['ENOB'] for r in results]
    ax.bar(names, enobs, alpha=0.7)
    ax.set_ylabel('ENOB (bits)')
    ax.set_title('Effect of TDC Non-Idealities on ENOB')
    ax.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('example3_tdc_nonidealities.png', dpi=150, bbox_inches='tight')
    print("\nPlot saved as 'example3_tdc_nonidealities.png'")
    plt.close()
    
    return results


def run_filter_comparison():
    """Compare different filter architectures."""
    print("\n" + "=" * 80)
    print("EXAMPLE 4: Filter Architecture Comparison")
    print("=" * 80)
    
    simulator = DeltaSigmaSimulator()
    
    # Compare all filter types
    df = simulator.run_parameter_sweep(
        base_config={
            'architecture': 'Hybrid-TDC',
            'order': 2,
            'osr': 128,
            'input_freq': 10e3,
            'tdc_config': {
                'bin_width_ps': 50.0,
                'dnl_model': 'ideal',
                'jitter_rms_ps': 5.0
            }
        },
        sweep_params={
            'filter_type': ['F1', 'F2', 'F3', 'F4']
        }
    )
    
    print("\nFilter Performance Summary:")
    print(df[['filter_type', 'ENOB', 'SNR_dB', 'SFDR_dB', 
             'resources_multipliers', 'resources_adders']].to_string(index=False))
    
    # Create comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Performance comparison
    ax1 = axes[0]
    x = np.arange(len(df))
    width = 0.25
    ax1.bar(x - width, df['ENOB'], width, label='ENOB', alpha=0.7)
    ax1.bar(x, df['SNR_dB']/10, width, label='SNR/10', alpha=0.7)
    ax1.bar(x + width, df['SFDR_dB']/10, width, label='SFDR/10', alpha=0.7)
    ax1.set_xlabel('Filter Type')
    ax1.set_ylabel('Value')
    ax1.set_title('Performance Comparison')
    ax1.set_xticks(x)
    ax1.set_xticklabels(df['filter_type'])
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Resource comparison
    ax2 = axes[1]
    ax2.bar(df['filter_type'], df['resources_multipliers'], alpha=0.7, label='Multipliers')
    ax2.bar(df['filter_type'], df['resources_adders'], alpha=0.7, label='Adders')
    ax2.set_xlabel('Filter Type')
    ax2.set_ylabel('Resource Count')
    ax2.set_title('FPGA Resource Usage')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('example4_filter_comparison.png', dpi=150, bbox_inches='tight')
    print("\nPlot saved as 'example4_filter_comparison.png'")
    plt.close()
    
    return df


def run_full_characterization():
    """Run full characterization of best architecture."""
    print("\n" + "=" * 80)
    print("EXAMPLE 5: Full Characterization")
    print("=" * 80)
    
    simulator = DeltaSigmaSimulator()
    
    results = simulator.run_full_characterization(
        architecture='Hybrid-TDC',
        order=2,
        osr=128,
        filter_type='F1',
        tdc_config={
            'bin_width_ps': 50.0,
            'dnl_model': 'random',
            'jitter_rms_ps': 5.0
        }
    )
    
    # Plot frequency sweep
    freq_sweep = results['frequency_sweep']
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_snr_vs_frequency(freq_sweep, group_by='order', title='SNR vs Input Frequency')
    plt.savefig('example5_frequency_sweep.png', dpi=150, bbox_inches='tight')
    print("\nFrequency sweep plot saved as 'example5_frequency_sweep.png'")
    plt.close()
    
    # Plot amplitude sweep
    amp_sweep = results['amplitude_sweep']
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(amp_sweep['input_amplitude_dbfs'], amp_sweep['ENOB'], marker='o', linewidth=2)
    ax.set_xlabel('Input Amplitude (dBFS)')
    ax.set_ylabel('ENOB (bits)')
    ax.set_title('ENOB vs Input Amplitude')
    ax.grid(True, alpha=0.3)
    plt.savefig('example5_amplitude_sweep.png', dpi=150, bbox_inches='tight')
    print("Amplitude sweep plot saved as 'example5_amplitude_sweep.png'")
    plt.close()
    
    # Plot dither effect
    dither_sweep = results['dither_sweep']
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(dither_sweep['dither_amplitude'], dither_sweep['ENOB'], 
           marker='o', linewidth=2, label='ENOB')
    if 'idle_num_tones' in dither_sweep.columns:
        ax2 = ax.twinx()
        ax2.plot(dither_sweep['dither_amplitude'], dither_sweep['idle_num_tones'], 
                marker='s', linewidth=2, color='orange', label='Idle Tones')
        ax2.set_ylabel('Number of Idle Tones', color='orange')
    ax.set_xlabel('Dither Amplitude (LSB)')
    ax.set_ylabel('ENOB (bits)')
    ax.set_title('Effect of Dither on ENOB and Idle Tones')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left')
    plt.savefig('example5_dither_effect.png', dpi=150, bbox_inches='tight')
    print("Dither effect plot saved as 'example5_dither_effect.png'")
    plt.close()
    
    # Save all results
    for key, df in results.items():
        save_results(df, f'characterization_{key}.csv')
    
    return results


def run_osr_sweep():
    """Run comprehensive OSR sweep."""
    print("\n" + "=" * 80)
    print("EXAMPLE 6: OSR Sweep Study")
    print("=" * 80)
    
    simulator = DeltaSigmaSimulator()
    
    # OSR sweep for different orders
    df = simulator.run_parameter_sweep(
        base_config={
            'architecture': 'Hybrid-TDC',
            'filter_type': 'F1',
            'input_freq': 10e3,
            'tdc_config': {
                'bin_width_ps': 50.0,
                'dnl_model': 'ideal',
                'jitter_rms_ps': 0.0
            }
        },
        sweep_params={
            'order': [1, 2, 3],
            'osr': [16, 32, 64, 128, 256, 512]
        }
    )
    
    # Plot ENOB vs OSR
    fig = plot_enob_vs_osr(df, group_by='order', title='ENOB vs OSR for Different Loop Orders')
    plt.savefig('example6_osr_sweep.png', dpi=150, bbox_inches='tight')
    print("\nPlot saved as 'example6_osr_sweep.png'")
    plt.close()
    
    # Theoretical ENOB increase: 0.5 bits per doubling of OSR for 1st order
    # 1.5 bits per doubling for 2nd order, 2.5 bits for 3rd order
    print("\nENOB vs OSR Summary:")
    for order in [1, 2, 3]:
        order_data = df[df['order'] == order]
        print(f"\nOrder {order}:")
        for _, row in order_data.iterrows():
            print(f"  OSR={row['osr']:3d}: ENOB={row['ENOB']:5.2f} bits, SNR={row['SNR_dB']:6.2f} dB")
    
    save_results(df, 'osr_sweep_results.csv')
    
    return df


def generate_summary_report():
    """Generate final summary report."""
    print("\n" + "=" * 80)
    print("GENERATING SUMMARY REPORT")
    print("=" * 80)
    
    simulator = DeltaSigmaSimulator()
    
    # Run comprehensive comparison
    df = simulator.compare_architectures(
        architectures=['RC', 'Hybrid-TDC'],
        orders=[1, 2, 3],
        osrs=[32, 64, 128, 256],
        filter_types=['F1', 'F2', 'F3', 'F4'],
        input_freq=10e3
    )
    
    # Generate report
    report = create_summary_report(df)
    
    # Save report
    with open('simulation_summary_report.txt', 'w') as f:
        f.write(report)
    
    print(report)
    print("\nReport saved as 'simulation_summary_report.txt'")
    
    return report


def main():
    """Main function to run all examples."""
    print("""
    ╔══════════════════════════════════════════════════════════════════════╗
    ║     Delta-Sigma ADC Simulator for FPGA Implementation               ║
    ║     Hybrid ΣΔ-TDC Architecture Evaluation                           ║
    ╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Create output directory
    output_dir = Path('simulation_results')
    output_dir.mkdir(exist_ok=True)
    
    # Run all examples
    try:
        # Example 1: Basic single simulation
        result1 = run_basic_example()
        
        # Example 2: Architecture comparison
        df2 = run_architecture_comparison()
        
        # Example 3: TDC non-idealities
        results3 = run_tdc_nonidealities_study()
        
        # Example 4: Filter comparison
        df4 = run_filter_comparison()
        
        # Example 5: Full characterization
        results5 = run_full_characterization()
        
        # Example 6: OSR sweep
        df6 = run_osr_sweep()
        
        # Generate summary report
        report = generate_summary_report()
        
        print("\n" + "=" * 80)
        print("SIMULATION COMPLETE!")
        print("=" * 80)
        print("\nGenerated files:")
        print("  - example1_basic.png")
        print("  - example2_architecture_comparison.png")
        print("  - example3_tdc_nonidealities.png")
        print("  - example4_filter_comparison.png")
        print("  - example5_*.png (multiple files)")
        print("  - example6_osr_sweep.png")
        print("  - *.csv (result files)")
        print("  - simulation_summary_report.txt")
        
    except Exception as e:
        print(f"\n❌ Error during simulation: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
