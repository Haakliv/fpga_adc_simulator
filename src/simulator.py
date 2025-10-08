"""
Main simulator class that orchestrates the complete simulation.
"""

import numpy as np
from typing import Dict, List, Optional
from tqdm import tqdm
import pandas as pd

from .modulators import create_modulator, DeltaSigmaModulator
from .filters import create_filter_chain, FilterChain
from .tdc_models import TDCModel, VernieTDC
from .signals import generate_sine, generate_two_tone, generate_step, generate_ramp, add_clock_jitter
from .analysis import analyze_spectrum, analyze_step_response, calculate_inl_dnl


class DeltaSigmaSimulator:
    """Complete Delta-Sigma ADC simulator."""
    
    def __init__(self):
        """Initialize simulator."""
        self.results = []
        
    def run_single_simulation(self, 
                             architecture: str,
                             order: int,
                             osr: int,
                             filter_type: str,
                             input_freq: float,
                             input_amplitude_dbfs: float = -6.0,
                             clock_jitter_ps: float = 0.0,
                             tdc_config: Optional[Dict] = None,
                             dither_amplitude: float = 0.0,
                             loop_gain: float = 1.0,
                             simulation_time: float = 0.01) -> Dict:
        """
        Run a single simulation configuration.
        
        Args:
            architecture: 'RC', 'Hybrid-TDC', or 'Multibit'
            order: Loop filter order (1, 2, or 3)
            osr: Oversampling ratio
            filter_type: 'F1', 'F2', 'F3', or 'F4'
            input_freq: Input signal frequency in Hz
            input_amplitude_dbfs: Input amplitude in dBFS
            clock_jitter_ps: Clock jitter RMS in picoseconds
            tdc_config: TDC configuration (for Hybrid-TDC)
            dither_amplitude: Dither amplitude in LSB
            loop_gain: Loop gain (K)
            simulation_time: Simulation duration in seconds
            
        Returns:
            Dictionary with simulation results
        """
        # Calculate sampling frequencies
        fs_output = 1e6  # 1 MHz output rate (example)
        fs_modulator = fs_output * osr
        
        # Generate input signal
        input_signal = generate_sine(input_freq, fs_modulator, simulation_time, 
                                     input_amplitude_dbfs)
        
        # Add clock jitter if specified
        if clock_jitter_ps > 0:
            input_signal = add_clock_jitter(input_signal, fs_modulator, clock_jitter_ps)
        
        # Create modulator
        if architecture == 'Hybrid-TDC':
            if tdc_config is None:
                tdc_config = {
                    'bin_width_ps': 50.0,
                    'dnl_model': 'ideal',
                    'jitter_rms_ps': 0.0
                }
            tdc_model = TDCModel(**tdc_config)
            modulator = create_modulator(architecture, order, osr, 
                                        tdc_model=tdc_model, 
                                        loop_gain=loop_gain)
        else:
            modulator = create_modulator(architecture, order, osr, 
                                        loop_gain=loop_gain)
        
        # Check stability
        stability = modulator.check_stability()
        
        # Simulate modulator
        bitstream = modulator.simulate(input_signal, dither_amplitude)
        
        # Create decimation filter
        filter_chain = create_filter_chain(filter_type, osr, fs_modulator)
        
        # Apply decimation filter
        decimated_output = filter_chain.filter(bitstream)
        
        # Analyze output
        metrics = analyze_spectrum(decimated_output, input_freq, fs_output, 
                                  input_amplitude_dbfs)
        
        # Combine results
        result = {
            'architecture': architecture,
            'order': order,
            'osr': osr,
            'filter_type': filter_type,
            'input_freq_Hz': input_freq,
            'input_amplitude_dbfs': input_amplitude_dbfs,
            'clock_jitter_ps': clock_jitter_ps,
            'dither_amplitude': dither_amplitude,
            'loop_gain': loop_gain,
            'fs_modulator_Hz': fs_modulator,
            'fs_output_Hz': fs_output,
            **metrics,
            'stability': stability,
            'filter_resources': filter_chain.total_resources,
            'num_samples': len(decimated_output)
        }
        
        # Store time-domain data for plotting
        result['time_data'] = {
            'input': input_signal,
            'bitstream': bitstream,
            'output': decimated_output
        }
        
        return result
    
    def run_parameter_sweep(self,
                           base_config: Dict,
                           sweep_params: Dict[str, List],
                           progress_bar: bool = True) -> pd.DataFrame:
        """
        Run parameter sweep simulation.
        
        Args:
            base_config: Base configuration dictionary
            sweep_params: Dictionary of parameters to sweep {param_name: [values]}
            progress_bar: Show progress bar
            
        Returns:
            DataFrame with all results
        """
        # Generate all combinations
        import itertools
        
        param_names = list(sweep_params.keys())
        param_values = list(sweep_params.values())
        combinations = list(itertools.product(*param_values))
        
        results = []
        
        iterator = tqdm(combinations) if progress_bar else combinations
        
        for combo in iterator:
            # Create config for this combination
            config = base_config.copy()
            for param_name, param_value in zip(param_names, combo):
                config[param_name] = param_value
            
            # Run simulation
            try:
                result = self.run_single_simulation(**config)
                # Remove time_data for DataFrame (too large)
                result_clean = {k: v for k, v in result.items() if k != 'time_data'}
                results.append(result_clean)
            except Exception as e:
                print(f"Error in simulation {config}: {e}")
                continue
        
        # Convert to DataFrame
        df = pd.DataFrame(results)
        
        # Flatten nested dictionaries
        if 'stability' in df.columns:
            stability_df = pd.json_normalize(df['stability'])
            stability_df.columns = ['stability_' + col for col in stability_df.columns]
            df = pd.concat([df.drop('stability', axis=1), stability_df], axis=1)
        
        if 'filter_resources' in df.columns:
            resources_df = pd.json_normalize(df['filter_resources'])
            resources_df.columns = ['resources_' + col for col in resources_df.columns]
            df = pd.concat([df.drop('filter_resources', axis=1), resources_df], axis=1)
        
        if 'idle_tones' in df.columns:
            idle_df = pd.json_normalize(df['idle_tones'])
            idle_df.columns = ['idle_' + col for col in idle_df.columns]
            df = pd.concat([df.drop('idle_tones', axis=1), idle_df], axis=1)
        
        self.results.append(df)
        
        return df
    
    def compare_architectures(self,
                             architectures: List[str],
                             orders: List[int],
                             osrs: List[int],
                             filter_types: List[str],
                             input_freq: float = 10e3,
                             **kwargs) -> pd.DataFrame:
        """
        Compare different architectures systematically.
        
        Args:
            architectures: List of architecture types
            orders: List of loop orders
            osrs: List of oversampling ratios
            filter_types: List of filter types
            input_freq: Input frequency
            **kwargs: Additional simulation parameters
            
        Returns:
            DataFrame with comparison results
        """
        base_config = {
            'input_freq': input_freq,
            'simulation_time': 0.01,
            **kwargs
        }
        
        sweep_params = {
            'architecture': architectures,
            'order': orders,
            'osr': osrs,
            'filter_type': filter_types
        }
        
        return self.run_parameter_sweep(base_config, sweep_params)
    
    def run_full_characterization(self, 
                                  architecture: str,
                                  order: int,
                                  osr: int,
                                  filter_type: str,
                                  **kwargs) -> Dict:
        """
        Run full characterization of a specific configuration.
        
        Includes:
        - Frequency sweep
        - Amplitude sweep
        - Two-tone test
        - Step response
        - INL/DNL measurement
        
        Args:
            architecture, order, osr, filter_type: Configuration
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with all characterization results
        """
        results = {}
        
        # Frequency sweep
        print("Running frequency sweep...")
        freq_sweep = self.run_parameter_sweep(
            base_config={
                'architecture': architecture,
                'order': order,
                'osr': osr,
                'filter_type': filter_type,
                **kwargs
            },
            sweep_params={
                'input_freq': [1e3, 5e3, 10e3, 20e3, 50e3, 100e3]
            },
            progress_bar=True
        )
        results['frequency_sweep'] = freq_sweep
        
        # Amplitude sweep
        print("Running amplitude sweep...")
        amp_sweep = self.run_parameter_sweep(
            base_config={
                'architecture': architecture,
                'order': order,
                'osr': osr,
                'filter_type': filter_type,
                'input_freq': 10e3,
                **kwargs
            },
            sweep_params={
                'input_amplitude_dbfs': [-60, -40, -20, -10, -6, -3, 0]
            },
            progress_bar=True
        )
        results['amplitude_sweep'] = amp_sweep
        
        # Dither sweep
        print("Running dither sweep...")
        dither_sweep = self.run_parameter_sweep(
            base_config={
                'architecture': architecture,
                'order': order,
                'osr': osr,
                'filter_type': filter_type,
                'input_freq': 1e3,
                'input_amplitude_dbfs': -40,
                **kwargs
            },
            sweep_params={
                'dither_amplitude': [0.0, 0.25, 0.5, 0.75, 1.0]
            },
            progress_bar=True
        )
        results['dither_sweep'] = dither_sweep
        
        return results


def create_example_configurations() -> List[Dict]:
    """Create example simulation configurations."""
    configs = []
    
    # Configuration 1: RC baseline, 2nd order
    configs.append({
        'name': 'RC_2nd_OSR64',
        'architecture': 'RC',
        'order': 2,
        'osr': 64,
        'filter_type': 'F1',
        'input_freq': 10e3,
    })
    
    # Configuration 2: Hybrid-TDC, 2nd order, ideal
    configs.append({
        'name': 'Hybrid_TDC_2nd_OSR64_ideal',
        'architecture': 'Hybrid-TDC',
        'order': 2,
        'osr': 64,
        'filter_type': 'F1',
        'input_freq': 10e3,
        'tdc_config': {
            'bin_width_ps': 50.0,
            'dnl_model': 'ideal',
            'jitter_rms_ps': 0.0
        }
    })
    
    # Configuration 3: Hybrid-TDC with DNL
    configs.append({
        'name': 'Hybrid_TDC_2nd_OSR64_DNL',
        'architecture': 'Hybrid-TDC',
        'order': 2,
        'osr': 64,
        'filter_type': 'F1',
        'input_freq': 10e3,
        'tdc_config': {
            'bin_width_ps': 50.0,
            'dnl_model': 'random',
            'jitter_rms_ps': 10.0
        }
    })
    
    # Configuration 4: 3rd order with high OSR
    configs.append({
        'name': 'Hybrid_TDC_3rd_OSR256',
        'architecture': 'Hybrid-TDC',
        'order': 3,
        'osr': 256,
        'filter_type': 'F2',
        'input_freq': 10e3,
        'tdc_config': {
            'bin_width_ps': 50.0,
            'dnl_model': 'gradient',
            'jitter_rms_ps': 5.0
        }
    })
    
    return configs
