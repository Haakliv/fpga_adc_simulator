"""
Visualization and plotting utilities.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from typing import Dict, Optional, List
import pandas as pd


def plot_spectrum(freqs: np.ndarray, spectrum_db: np.ndarray, 
                 title: str = "Output Spectrum",
                 signal_bin: Optional[int] = None,
                 ax: Optional[plt.Axes] = None) -> plt.Figure:
    """Plot frequency spectrum."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.figure
    
    ax.plot(freqs / 1e3, spectrum_db, linewidth=0.5)
    
    if signal_bin is not None:
        ax.axvline(freqs[signal_bin] / 1e3, color='r', linestyle='--', 
                  label=f'Signal @ {freqs[signal_bin]/1e3:.2f} kHz', alpha=0.7)
    
    ax.set_xlabel('Frequency (kHz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    return fig


def plot_time_domain(time_data: Dict, fs: float, 
                    title: str = "Time Domain Signals",
                    max_samples: int = 1000) -> plt.Figure:
    """Plot time-domain signals."""
    fig = plt.figure(figsize=(12, 8))
    gs = GridSpec(3, 1, figure=fig, hspace=0.3)
    
    # Limit samples for readability
    if 'input' in time_data:
        input_sig = time_data['input'][:max_samples]
        t = np.arange(len(input_sig)) / fs * 1e3  # Convert to ms
        
        ax1 = fig.add_subplot(gs[0])
        ax1.plot(t, input_sig, linewidth=0.8)
        ax1.set_ylabel('Input')
        ax1.set_title(title)
        ax1.grid(True, alpha=0.3)
    
    if 'bitstream' in time_data:
        bitstream = time_data['bitstream'][:max_samples]
        t = np.arange(len(bitstream)) / fs * 1e3
        
        ax2 = fig.add_subplot(gs[1])
        ax2.plot(t, bitstream, linewidth=0.5)
        ax2.set_ylabel('Bitstream')
        ax2.grid(True, alpha=0.3)
    
    if 'output' in time_data:
        output = time_data['output'][:min(max_samples, len(time_data['output']))]
        t_out = np.arange(len(output)) / (fs / len(time_data['bitstream']) * len(output)) * 1e3
        
        ax3 = fig.add_subplot(gs[2])
        ax3.plot(t_out, output, linewidth=0.8)
        ax3.set_xlabel('Time (ms)')
        ax3.set_ylabel('Output')
        ax3.grid(True, alpha=0.3)
    
    return fig


def plot_ntf(modulator, title: str = "Noise Transfer Function") -> plt.Figure:
    """Plot NTF magnitude response."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    f, H_dB = modulator.get_ntf_response()
    
    ax.plot(f, H_dB, linewidth=2)
    ax.axhline(0, color='k', linestyle='--', alpha=0.3)
    ax.set_xlabel('Normalized Frequency (f/fs)')
    ax.set_ylabel('Magnitude (dB)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 0.5])
    
    return fig


def plot_filter_response(filter_chain, fs: float,
                        title: str = "Filter Frequency Response") -> plt.Figure:
    """Plot decimation filter response."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    f, H_dB = filter_chain.get_total_response(fs)
    
    ax.plot(f / 1e3, H_dB, linewidth=2)
    ax.set_xlabel('Frequency (kHz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.axhline(-3, color='r', linestyle='--', alpha=0.5, label='-3 dB')
    ax.legend()
    
    return fig


def plot_enob_vs_osr(df: pd.DataFrame, 
                    group_by: str = 'architecture',
                    title: str = "ENOB vs OSR") -> plt.Figure:
    """Plot ENOB vs OSR comparison."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for name, group in df.groupby(group_by):
        ax.plot(group['osr'], group['ENOB'], marker='o', label=name, linewidth=2)
    
    ax.set_xlabel('Oversampling Ratio (OSR)')
    ax.set_ylabel('ENOB (bits)')
    ax.set_title(title)
    ax.set_xscale('log', base=2)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    return fig


def plot_snr_vs_frequency(df: pd.DataFrame,
                         group_by: str = 'filter_type',
                         title: str = "SNR vs Frequency") -> plt.Figure:
    """Plot SNR vs input frequency."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for name, group in df.groupby(group_by):
        ax.plot(group['input_freq_Hz'] / 1e3, group['SNR_dB'], 
               marker='o', label=name, linewidth=2)
    
    ax.set_xlabel('Input Frequency (kHz)')
    ax.set_ylabel('SNR (dB)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    return fig


def plot_performance_summary(result: Dict, 
                            title: str = "Performance Summary") -> plt.Figure:
    """Create comprehensive performance summary plot."""
    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    # Spectrum
    ax1 = fig.add_subplot(gs[0, :])
    plot_spectrum(result['freqs'], result['spectrum_db'], 
                 f"{title} - Spectrum", result['signal_bin'], ax=ax1)
    
    # Metrics table
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.axis('off')
    
    metrics_text = f"""
    ENOB: {result['ENOB']:.2f} bits
    SNR: {result['SNR_dB']:.2f} dB
    SINAD: {result['SINAD_dB']:.2f} dB
    THD: {result['THD_dB']:.2f} dB
    SFDR: {result['SFDR_dB']:.2f} dB
    
    OSR: {result['osr']}
    Order: {result['order']}
    Filter: {result['filter_type']}
    """
    
    ax2.text(0.1, 0.9, metrics_text, transform=ax2.transAxes, 
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Resources
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis('off')
    
    resources = result['filter_resources']
    resources_text = f"""
    FPGA Resources:
    
    Multipliers: {resources['multipliers']}
    Adders: {resources['adders']}
    Delays: {resources['delay_elements']}
    
    Stability:
    NTF Peak: {result['stability']['ntf_peak_db']:.2f} dB
    Stable: {result['stability']['is_stable']}
    """
    
    ax3.text(0.1, 0.9, resources_text, transform=ax3.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    # Time domain (if available)
    if 'time_data' in result:
        ax4 = fig.add_subplot(gs[2, :])
        time_data = result['time_data']
        if 'output' in time_data:
            output = time_data['output'][:500]
            ax4.plot(output, linewidth=0.8)
            ax4.set_xlabel('Sample')
            ax4.set_ylabel('Output')
            ax4.set_title('Output Time Domain')
            ax4.grid(True, alpha=0.3)
    
    return fig


def plot_architecture_comparison(df: pd.DataFrame) -> plt.Figure:
    """Create comprehensive architecture comparison plots."""
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    # ENOB vs OSR
    ax1 = fig.add_subplot(gs[0, 0])
    for arch, group in df.groupby('architecture'):
        osr_order = group.groupby('osr')['ENOB'].mean()
        ax1.plot(osr_order.index, osr_order.values, marker='o', label=arch, linewidth=2)
    ax1.set_xlabel('OSR')
    ax1.set_ylabel('ENOB (bits)')
    ax1.set_title('ENOB vs OSR')
    ax1.set_xscale('log', base=2)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # SNR vs Order
    ax2 = fig.add_subplot(gs[0, 1])
    for arch, group in df.groupby('architecture'):
        order_snr = group.groupby('order')['SNR_dB'].mean()
        ax2.plot(order_snr.index, order_snr.values, marker='s', label=arch, linewidth=2)
    ax2.set_xlabel('Loop Order')
    ax2.set_ylabel('SNR (dB)')
    ax2.set_title('SNR vs Loop Order')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # SFDR comparison
    ax3 = fig.add_subplot(gs[0, 2])
    for arch, group in df.groupby('architecture'):
        filter_sfdr = group.groupby('filter_type')['SFDR_dB'].mean()
        ax3.bar(filter_sfdr.index + f'_{arch}', filter_sfdr.values, label=arch, alpha=0.7)
    ax3.set_xlabel('Filter Type')
    ax3.set_ylabel('SFDR (dB)')
    ax3.set_title('SFDR by Filter Type')
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.legend()
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Resources comparison
    ax4 = fig.add_subplot(gs[1, 0])
    filter_resources = df.groupby('filter_type')['resources_multipliers'].mean()
    ax4.bar(filter_resources.index, filter_resources.values, alpha=0.7)
    ax4.set_xlabel('Filter Type')
    ax4.set_ylabel('Multipliers')
    ax4.set_title('FPGA Multiplier Usage')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Stability
    ax5 = fig.add_subplot(gs[1, 1])
    if 'stability_ntf_peak_db' in df.columns:
        for order, group in df.groupby('order'):
            osr_peak = group.groupby('osr')['stability_ntf_peak_db'].mean()
            ax5.plot(osr_peak.index, osr_peak.values, marker='o', label=f'Order {order}')
        ax5.set_xlabel('OSR')
        ax5.set_ylabel('NTF Peak (dB)')
        ax5.set_title('Stability (NTF Peaking)')
        ax5.axhline(3.5, color='r', linestyle='--', alpha=0.5, label='Stability limit')
        ax5.set_xscale('log', base=2)
        ax5.grid(True, alpha=0.3)
        ax5.legend()
    
    # Performance/Resource tradeoff
    ax6 = fig.add_subplot(gs[1, 2])
    if 'resources_multipliers' in df.columns:
        scatter = ax6.scatter(df['resources_multipliers'], df['ENOB'], 
                            c=df['osr'], cmap='viridis', s=100, alpha=0.6)
        ax6.set_xlabel('Multipliers')
        ax6.set_ylabel('ENOB (bits)')
        ax6.set_title('ENOB vs Resource Usage')
        ax6.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax6, label='OSR')
    
    fig.suptitle('Delta-Sigma Architecture Comparison', fontsize=16, fontweight='bold')
    
    return fig


def save_results(df: pd.DataFrame, filename: str = 'simulation_results.csv'):
    """Save results to CSV."""
    # Remove any remaining nested structures
    df_save = df.copy()
    
    # Drop columns that can't be serialized
    cols_to_drop = [col for col in df_save.columns if df_save[col].dtype == 'object']
    for col in cols_to_drop:
        if col not in ['architecture', 'filter_type']:
            try:
                df_save = df_save.drop(col, axis=1)
            except:
                pass
    
    df_save.to_csv(filename, index=False)
    print(f"Results saved to {filename}")


def create_summary_report(df: pd.DataFrame) -> str:
    """Generate text summary report."""
    report = []
    report.append("=" * 80)
    report.append("DELTA-SIGMA ADC SIMULATION SUMMARY REPORT")
    report.append("=" * 80)
    report.append("")
    
    # Best configurations
    report.append("BEST CONFIGURATIONS:")
    report.append("-" * 80)
    
    best_enob = df.loc[df['ENOB'].idxmax()]
    report.append(f"\nHighest ENOB: {best_enob['ENOB']:.2f} bits")
    report.append(f"  Architecture: {best_enob['architecture']}, Order: {best_enob['order']}, OSR: {best_enob['osr']}, Filter: {best_enob['filter_type']}")
    
    best_snr = df.loc[df['SNR_dB'].idxmax()]
    report.append(f"\nHighest SNR: {best_snr['SNR_dB']:.2f} dB")
    report.append(f"  Architecture: {best_snr['architecture']}, Order: {best_snr['order']}, OSR: {best_snr['osr']}, Filter: {best_snr['filter_type']}")
    
    if 'resources_multipliers' in df.columns:
        # Best performance per resource
        df['enob_per_mult'] = df['ENOB'] / (df['resources_multipliers'] + 1)
        best_efficiency = df.loc[df['enob_per_mult'].idxmax()]
        report.append(f"\nBest ENOB/Resource: {best_efficiency['enob_per_mult']:.3f}")
        report.append(f"  Architecture: {best_efficiency['architecture']}, Order: {best_efficiency['order']}, OSR: {best_efficiency['osr']}, Filter: {best_efficiency['filter_type']}")
    
    report.append("")
    report.append("=" * 80)
    
    # Architecture comparison
    report.append("\nARCHITECTURE COMPARISON:")
    report.append("-" * 80)
    
    for arch, group in df.groupby('architecture'):
        report.append(f"\n{arch}:")
        report.append(f"  Avg ENOB: {group['ENOB'].mean():.2f} bits (std: {group['ENOB'].std():.2f})")
        report.append(f"  Avg SNR: {group['SNR_dB'].mean():.2f} dB (std: {group['SNR_dB'].std():.2f})")
        report.append(f"  Avg SFDR: {group['SFDR_dB'].mean():.2f} dB (std: {group['SFDR_dB'].std():.2f})")
    
    report.append("")
    report.append("=" * 80)
    
    return "\n".join(report)
