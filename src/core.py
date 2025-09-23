"""
Core delta-sigma modulator implementations with proper stimulus, CIC decimation, and SNDR analysis.
Implements coherent tone testing, realistic modulator physics, and accurate performance measurement.
"""

import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Dict
import warnings

def create_coherent_test_signal(fs: float, N_out: int, osr: int, k: int = 7, amplitude: float = 0.5) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Create coherent test signal with proper stimulus parameters.
    
    Args:
        fs: Sampling frequency
        N_out: Desired output length (constant, e.g., 4096)
        osr: Oversampling ratio
        k: Coherent tone multiplier (small, coprime with N_out)
        amplitude: Signal amplitude (0-1, where 1.0 is full-scale)
    
    Returns:
        (time_array, signal, actual_fin)
    """
    # Ensure k is coprime with N_out (convert to integers for GCD)
    k = int(k)
    N_out = int(N_out)
    while np.gcd(k, N_out) != 1:
        k += 1
    
    # Calculate input parameters
    N_in = osr * N_out
    fs_out = fs / osr
    fin = k * fs_out / N_out  # Coherent tone frequency
    
    # Generate time array and signal
    t = np.arange(N_in) / fs
    signal_in = amplitude * np.sin(2 * np.pi * fin * t)
    
    return t, signal_in, fin

class CICDecimator:
    """
    Proper CIC (Cascaded Integrator-Comb) decimator implementation.
    Implements: integrators → ↓R → combs with proper normalization.
    """
    
    def __init__(self, decimation_factor: int, num_stages: int = 3, differential_delay: int = 1):
        self.R = decimation_factor  # Total decimation factor
        self.N = num_stages  # Number of stages (3 for sinc³, classic for 1st-order ΣΔ)
        self.M = differential_delay  # Differential delay (usually 1)
        
        # CIC gain compensation
        self.gain = (self.R * self.M) ** self.N
        
        # State variables
        self.integrator_states = np.zeros(self.N)
        self.comb_delays = [np.zeros(self.M) for _ in range(self.N)]
        self.sample_count = 0
    
    def reset(self):
        """Reset filter states."""
        self.integrator_states = np.zeros(self.N)
        self.comb_delays = [np.zeros(self.M) for _ in range(self.N)]
        self.sample_count = 0
    
    def process(self, input_signal: np.ndarray) -> np.ndarray:
        """Process signal through CIC filter."""
        output = []
        
        for sample in input_signal:
            # Integrator stages (run at high sample rate)
            current = sample
            for i in range(self.N):
                self.integrator_states[i] += current
                current = self.integrator_states[i]
            
            # Decimation - only process combs after R samples (not at first sample)
            if (self.sample_count + 1) % self.R == 0:
                # Comb stages (run at decimated rate)
                comb_input = current
                
                for i in range(self.N):
                    # Get M-delayed input to this comb stage
                    delayed_sample = self.comb_delays[i][-1]  # M-1 delay
                    
                    # Comb difference: y[n] = x[n] - x[n-M]
                    comb_output = comb_input - delayed_sample
                    
                    # Update delay line with the INPUT to this comb stage
                    self.comb_delays[i][1:] = self.comb_delays[i][:-1]
                    self.comb_delays[i][0] = comb_input  # Store comb INPUT, not output
                    
                    # Output of this comb becomes input to next comb
                    comb_input = comb_output
                
                # Apply gain compensation and append
                output.append(comb_input / self.gain)
            
            self.sample_count += 1
        
        return np.array(output)

class TwoStageDecimator:
    """
    Two-stage decimation: CIC → FIR equalization/LPF → decimation.
    Implements R1 * R2 = OSR structure.
    """
    
    def __init__(self, osr: int, use_two_stage: bool = True):
        self.osr = osr
        self.use_two_stage = use_two_stage
        
        # Use auto-factoring to determine optimal R1, R2 and filter sizes
        self.R1, self.R2, self.eq_taps, self.aa_taps = auto_factor_osr(osr)
        
        # Override to single stage if requested
        if not use_two_stage:
            self.R1 = osr
            self.R2 = 1
            self.eq_taps = 0
            self.aa_taps = 0
        
        # Initialize CIC filter (sinc³ for first-order ΣΔ)
        self.cic_filter = CICDecimator(self.R1, num_stages=3)
        
        # Design CIC equalization and final LPF if using two stages
        if self.R2 > 1:
            self._design_compensation_filters()
        else:
            # Single stage - no equalization needed
            self.has_equalization = False
            self.eq_coeffs = np.array([1.0])
            self.eq_delay = 0
    
    def _design_compensation_filters(self):
        """Design CIC equalization filter and final anti-aliasing filter."""
        # Stage 1: CIC droop equalization (only if needed)
        fs_cic = 1.0  # Normalized frequency for CIC output rate
        
        if self.eq_taps and self.eq_taps > 0:
            self.eq_coeffs = design_cic_eq(self.R1, N=3, M=1, taps=self.eq_taps, fs_cic=fs_cic)
            self.eq_delay = len(self.eq_coeffs) // 2
            self.has_equalization = True
        else:
            # No droop equalizer - pass through unchanged
            self.eq_coeffs = np.array([1.0])
            self.eq_delay = 0
            self.has_equalization = False
        
        # Stage 2: Anti-aliasing LPF for final decimation
        cutoff = 0.45 / self.R2  # Conservative cutoff
        taps = self.aa_taps  # Use auto-determined tap count
            
        if taps % 2 == 0:
            taps += 1
        
        self.lpf_coeffs = signal.firwin(taps, cutoff, window='hamming')
        self.lpf_delay = taps // 2
    
    def process(self, input_signal: np.ndarray) -> np.ndarray:
        """Process through two-stage decimation with optional CIC equalization."""
        # Stage 1: CIC decimation by R1
        self.cic_filter.reset()
        cic_output = self.cic_filter.process(input_signal)
        
        if self.R2 == 1:
            return cic_output
        
        # Stage 1b: CIC droop equalization (optional)
        if self.has_equalization:
            eq_output = signal.lfilter(self.eq_coeffs, 1, cic_output)
            # Compensate for equalization delay
            if self.eq_delay < len(eq_output):
                eq_output = eq_output[self.eq_delay:]
        else:
            # No equalization - pass through unchanged
            eq_output = cic_output
        
        # Stage 2: Anti-aliasing LPF + decimation by R2 using polyphase
        # Use resample_poly for efficient polyphase implementation
        # 
        # Technical Note: resample_poly(window=self.lpf_coeffs) accepts FIR kernels
        # and provides automatic delay compensation. For exact control of the AA filter,
        # use scipy.signal.upfirdn with explicit polyphase structure instead.
        try:
            # resample_poly handles delay compensation automatically
            final_output = signal.resample_poly(eq_output, up=1, down=self.R2, 
                                                window=self.lpf_coeffs, padtype='constant')
            return final_output
        except Exception:
            # Fallback to manual implementation if resample_poly fails
            lpf_output = signal.lfilter(self.lpf_coeffs, 1, eq_output)
            
            # Compensate for LPF delay
            if self.lpf_delay < len(lpf_output):
                lpf_output = lpf_output[self.lpf_delay:]
            
            # Final decimation by R2
            return lpf_output[::self.R2] if len(lpf_output) >= self.R2 else lpf_output

class SNDRAnalyzer:
    """
    Proper SNDR measurement with windowing and harmonic rejection.
    """
    
    @staticmethod
    def analyze_sndr(signal: np.ndarray, fs: float, fin: float, 
                     n_harmonics: int = 5, guard_bins: int = 2) -> Tuple[float, float]:
        """
        Measure SNDR with proper windowing and harmonic notching.
        Uses one-sided spectrum for consistent power calculation.
        """
        N = len(signal)
        if N < 64:
            return -100.0, -16.0  # Invalid for short signals
        
        # Apply Blackman window
        window = np.blackman(N)
        windowed = signal * window
        
        # Normalize by window power
        window_power = np.sum(window**2) / N
        windowed = windowed / np.sqrt(window_power)
        
        # Use real FFT for one-sided spectrum
        fft_result = np.fft.rfft(windowed) / N
        psd = np.abs(fft_result)**2
        
        # Account for two-sided to one-sided conversion (except DC and Nyquist)
        psd[1:-1] *= 2  # Double power for positive frequencies
        
        # Real frequency bins
        freq_bins = np.fft.rfftfreq(N, 1/fs)
        
        # Find fundamental bin
        fundamental_bin = int(np.round(fin * N / fs))
        if fundamental_bin >= len(psd):
            return -100.0, -16.0
        
        # Calculate signal power around fundamental (sum guard bins for better accuracy)
        signal_start = max(0, fundamental_bin - guard_bins)
        signal_end = min(len(psd), fundamental_bin + guard_bins + 1)
        signal_power = np.sum(psd[signal_start:signal_end])
        
        # Create noise mask (all bins except fundamental and harmonics)
        noise_mask = np.ones(len(psd), dtype=bool)
        
        # Notch DC
        noise_mask[0] = False
        
        # Notch fundamental and harmonics
        for h in range(1, n_harmonics + 2):  # Include fundamental (h=1)
            harmonic_bin = fundamental_bin * h
            if harmonic_bin < len(psd):
                start_bin = max(0, harmonic_bin - guard_bins)
                end_bin = min(len(psd), harmonic_bin + guard_bins + 1)
                noise_mask[start_bin:end_bin] = False
        
        # Calculate noise power from remaining bins
        noise_power = np.sum(psd[noise_mask])
        
        if noise_power <= 0 or signal_power <= 0:
            return -100.0, -16.0
        
        # SNDR calculation
        sndr = signal_power / noise_power
        sndr_db = 10 * np.log10(sndr)
        
        # ENOB calculation
        enob = (sndr_db - 1.76) / 6.02
        
        return sndr_db, enob

    @staticmethod
    def analyze_comprehensive(signal: np.ndarray, fs: float, fin: float, 
                            n_harmonics: int = 5, guard_bins: int = 2,
                            idle_tone_threshold_db: float = -80.0) -> dict:
        """
        Comprehensive spectral analysis including SNDR, SFDR, THD, and idle-tone detection.
        
        Args:
            signal: Time domain signal
            fs: Sampling frequency
            fin: Input frequency
            n_harmonics: Number of harmonics to analyze
            guard_bins: Guard bins around tones
            idle_tone_threshold_db: Threshold for idle tone detection (dB below fundamental)
            
        Returns:
            Dictionary with analysis results
        """
        N = len(signal)
        if N < 64:
            return {
                'sndr_db': -100.0, 'enob': -16.0, 'sfdr_db': -100.0, 'thd_db': -100.0,
                'idle_tones': [], 'harmonics_db': [], 'dc_level_db': -100.0
            }
        
        # Apply Blackman window
        window = np.blackman(N)
        windowed = signal * window
        
        # Normalize by window power
        window_power = np.sum(window**2) / N
        windowed = windowed / np.sqrt(window_power)
        
        # Use real FFT for one-sided spectrum
        fft_result = np.fft.rfft(windowed) / N
        psd = np.abs(fft_result)**2
        
        # Account for two-sided to one-sided conversion (except DC and Nyquist)
        psd[1:-1] *= 2  # Double power for positive frequencies
        
        # Real frequency bins
        freq_bins = np.fft.rfftfreq(N, 1/fs)
        
        # Find fundamental bin
        fundamental_bin = int(np.round(fin * N / fs))
        if fundamental_bin >= len(psd):
            return {
                'sndr_db': -100.0, 'enob': -16.0, 'sfdr_db': -100.0, 'thd_db': -100.0,
                'idle_tones': [], 'harmonics_db': [], 'dc_level_db': -100.0
            }
        
        # Calculate signal power around fundamental
        signal_start = max(0, fundamental_bin - guard_bins)
        signal_end = min(len(psd), fundamental_bin + guard_bins + 1)
        signal_power = np.sum(psd[signal_start:signal_end])
        
        # DC level
        dc_power = psd[0]
        dc_level_db = 10 * np.log10(dc_power) if dc_power > 0 else -200.0
        
        # Find and measure harmonics
        harmonic_powers = []
        harmonic_bins = []
        for h in range(2, n_harmonics + 2):  # Start from 2nd harmonic
            harmonic_bin = fundamental_bin * h
            if harmonic_bin < len(psd):
                harm_start = max(0, harmonic_bin - guard_bins)
                harm_end = min(len(psd), harmonic_bin + guard_bins + 1)
                harm_power = np.sum(psd[harm_start:harm_end])
                harmonic_powers.append(harm_power)
                harmonic_bins.append(harmonic_bin)
        
        # Convert harmonic powers to dB relative to fundamental
        harmonics_db = []
        if signal_power > 0:
            for harm_power in harmonic_powers:
                if harm_power > 0:
                    harmonics_db.append(10 * np.log10(harm_power / signal_power))
                else:
                    harmonics_db.append(-200.0)
        
        # Calculate THD (Total Harmonic Distortion)
        total_harmonic_power = sum(harmonic_powers)
        if signal_power > 0 and total_harmonic_power > 0:
            thd_db = 10 * np.log10(total_harmonic_power / signal_power)
        else:
            thd_db = -200.0
        
        # Create masks for SNDR and SFDR calculations
        signal_mask = np.zeros(len(psd), dtype=bool)
        signal_mask[signal_start:signal_end] = True
        
        distortion_mask = np.zeros(len(psd), dtype=bool)
        distortion_mask[0] = True  # Include DC
        for i, harm_bin in enumerate(harmonic_bins):
            harm_start = max(0, harm_bin - guard_bins)
            harm_end = min(len(psd), harm_bin + guard_bins + 1)
            distortion_mask[harm_start:harm_end] = True
        
        # SNDR: Signal power vs. noise + distortion (excluding fundamental and harmonics)
        noise_mask = ~(signal_mask | distortion_mask)
        noise_power = np.sum(psd[noise_mask])
        
        if signal_power > 0 and noise_power > 0:
            sndr_db = 10 * np.log10(signal_power / noise_power)
        else:
            sndr_db = -100.0
        
        # SFDR: Signal power vs. largest spurious tone
        # Find largest spur excluding fundamental, harmonics, and DC
        spur_mask = ~signal_mask  # Everything except fundamental
        spur_mask[0] = False      # Exclude DC
        
        if np.any(spur_mask):
            max_spur_power = np.max(psd[spur_mask])
            if signal_power > 0 and max_spur_power > 0:
                sfdr_db = 10 * np.log10(signal_power / max_spur_power)
            else:
                sfdr_db = 100.0  # No spurs found
        else:
            sfdr_db = 100.0
        
        # Idle tone detection: Look for high-Q bins near DC
        # Typical idle tones appear at low frequencies in delta-sigma modulators
        idle_tones = []
        if signal_power > 0:
            # Search in low frequency region (up to 1/10 of fundamental frequency)
            max_idle_bin = max(10, fundamental_bin // 10)
            idle_threshold_linear = signal_power * 10**(idle_tone_threshold_db / 10)
            
            for i in range(1, min(max_idle_bin, len(psd))):  # Skip DC
                if psd[i] > idle_threshold_linear:
                    # Check if it's not near fundamental or harmonics
                    is_near_signal = False
                    for check_bin in [fundamental_bin] + harmonic_bins:
                        if abs(i - check_bin) <= guard_bins * 2:
                            is_near_signal = True
                            break
                    
                    if not is_near_signal:
                        idle_tone_freq = freq_bins[i]
                        idle_tone_level_db = 10 * np.log10(psd[i] / signal_power)
                        idle_tones.append({
                            'frequency_hz': idle_tone_freq,
                            'level_db': idle_tone_level_db,
                            'bin': i
                        })
        
        # ENOB calculation
        enob = (sndr_db - 1.76) / 6.02
        
        return {
            'sndr_db': sndr_db,
            'enob': enob,
            'sfdr_db': sfdr_db,
            'thd_db': thd_db,
            'harmonics_db': harmonics_db,
            'dc_level_db': dc_level_db,
            'idle_tones': idle_tones,
            'fundamental_power_db': 10 * np.log10(signal_power) if signal_power > 0 else -200.0,
            'noise_floor_db': 10 * np.log10(noise_power / len(psd[noise_mask])) if noise_power > 0 else -200.0
        }
    
    @staticmethod
    def theoretical_enob(order: int, osr: int) -> float:
        """Calculate theoretical ENOB for delta-sigma modulator using correct formula.
        
        Args:
            order: Modulator order (WARNING: only 1st-order implementation available)
            osr: Oversampling ratio
            
        Returns:
            Theoretical ENOB in bits
            
        Note:
            This function calculates theoretical performance, but only 1st-order
            modulators are properly implemented in this codebase. Higher-order
            theoretical values are provided for reference only.
        """
        # Correct formula: SNR ≈ 6.02*N + 1.76 + 10*log10(((2*L+1)/(π^(2*L))) * OSR^(2*L+1))
        # where L is modulator order, N is quantizer bits (1 for 1-bit)
        if osr <= 0:
            return 0.0
        
        if order > 1:
            import warnings
            warnings.warn(
                f"Theoretical ENOB calculated for order {order}, but only 1st-order "
                f"modulators are properly implemented. Use theoretical values for "
                f"reference only.", UserWarning
            )
        
        # For 1-bit quantizer
        N_bits = 1
        L = order
        
        # Calculate the noise shaping factor with π^(2L) correction
        noise_shaping_factor = (2 * L + 1) / (np.pi ** (2 * L))
        
        # SNR in dB with correct formula
        snr_db = 6.02 * N_bits + 1.76 + 10 * np.log10(noise_shaping_factor * (osr ** (2 * L + 1)))
        
        # Convert to ENOB
        enob = (snr_db - 1.76) / 6.02
        
        return enob

class DeltaSigmaModulator:
    """Base class for delta-sigma modulators with proper physics."""
    
    def __init__(self, order: int = 1, osr: int = 64, enable_nonlinearity: bool = False, rng_seed: int = None):
        """Initialize delta-sigma modulator. Only 1st-order is supported."""
        if order > 1:
            raise NotImplementedError(f"Order {order} not supported. Use order=1 only.")
            
        self.order = order
        self.osr = osr
        self.enable_nonlinearity = enable_nonlinearity
        
        # Initialize per-instance RNG for reproducible results
        if rng_seed is not None:
            self.rng = np.random.RandomState(rng_seed)
        else:
            self.rng = np.random.RandomState(42)  # Fixed seed for reproducibility
            
        self.reset()
    
    def reset(self):
        """Reset modulator state."""
        if self.order == 1:
            self.state = 0.0
        else:
            # Should not reach here due to constructor check
            raise NotImplementedError(f"Order {self.order} not supported")
        self.output_history = []
    
    def process_sample(self, input_sample: float) -> float:
        """Process a single input sample."""
        if self.order == 1:
            return self._process_first_order(input_sample)
        else:
            # Should not reach here due to constructor check
            raise NotImplementedError(f"Order {self.order} not supported")
    
    def _process_first_order(self, x: float) -> float:
        """First-order modulator with optional nonlinearity."""
        # Get previous feedback
        feedback = self.output_history[-1] if self.output_history else 0.0
        
        # Integrator: accumulate the difference
        error = x - feedback
        self.state = self.state + error
        
        # Apply integrator leakage (optional)
        if self.enable_nonlinearity:
            leak_factor = 0.9999  # Very small leakage
            self.state *= leak_factor
        
        # Quantizer decision variable with optional offset/hysteresis/dither
        decision_variable = self.state
        if self.enable_nonlinearity:
            # Add quantizer non-idealities to the decision variable (not feedback)
            # Use per-instance seeded RNG for reproducible results
            offset = 0.01 * self.rng.randn()  # Small random offset
            dither = 0.005 * self.rng.randn()  # Small dither
            decision_variable += offset + dither
        
        # Quantizer
        output = 1.0 if decision_variable >= 0 else -1.0
        self.output_history.append(output)
        
        # Limit history length
        if len(self.output_history) > 10:
            self.output_history = self.output_history[-10:]
        
        return output

    # NOTE: 2nd-order implementation removed due to oversimplification
    # A proper 2nd-order implementation would require:
    # - Correct loop coefficients (a₁, k₁) 
    # - Feed-forward/feedback topology options
    # - Excess loop delay compensation
    # - Proper scaling and stability analysis
    # Use only 1st-order for reliable results.
    
    def process(self, input_signal: np.ndarray) -> np.ndarray:
        """Process complete signal."""
        output = np.zeros(len(input_signal))
        for i, sample in enumerate(input_signal):
            output[i] = self.process_sample(sample)
        return output

class DecimationFilter:
    """
    Wrapper for decimation filters with proper two-stage implementation.
    
    Implementation Notes:
    - Uses scipy.signal.resample_poly() with FIR window parameter for polyphase decimation
    - resample_poly() provides automatic delay compensation and efficient implementation
    - For exact control of anti-aliasing filter design, consider using scipy.signal.upfirdn
      with explicit polyphase structure instead of relying on resample_poly's built-in design
      
    Example of exact control alternative:
        # Instead of: resample_poly(x, up=1, down=R, window=h)
        # Use: upfirdn(h, x, up=1, down=R) with manual delay compensation
    """
    
    def __init__(self, decimation_factor: int, filter_type: str = "two_stage"):
        self.decimation_factor = decimation_factor
        self.filter_type = filter_type
        
        # Use two-stage decimation for better performance
        self.decimator = TwoStageDecimator(decimation_factor, 
                                         use_two_stage=(filter_type == "two_stage"))
    
    def process(self, input_signal: np.ndarray) -> np.ndarray:
        """Apply decimation filtering."""
        if self.decimation_factor == 1:
            return input_signal
        
        return self.decimator.process(input_signal)

class PerformanceAnalyzer:
    """Performance analysis with proper SNDR measurement."""
    
    @staticmethod
    def analyze_signal(signal: np.ndarray, fs: float, fin: float, 
                      plot: bool = False) -> Tuple[float, float]:
        """
        Analyze signal performance using proper SNDR measurement.
        
        Args:
            signal: Decimated output signal
            fs: Output sampling frequency
            fin: Input frequency
            plot: Whether to generate plots
        
        Returns:
            (sndr_db, enob)
        """
        if len(signal) < 64:
            return -100.0, -16.0
        
        # Use last N samples (skip transient)
        N_analyze = min(len(signal), 4096)
        if len(signal) > N_analyze:
            # Skip initial samples (transient)
            skip_samples = len(signal) - N_analyze
            signal_analyze = signal[skip_samples:]
        else:
            signal_analyze = signal
        
        # Perform SNDR analysis
        sndr_db, enob = SNDRAnalyzer.analyze_sndr(signal_analyze, fs, fin)
        
        if plot and len(signal_analyze) >= 256:
            plt.figure(figsize=(12, 8))
            
            # Time domain
            plt.subplot(2, 2, 1)
            t = np.arange(len(signal_analyze)) / fs
            plt.plot(t[:500] * 1000, signal_analyze[:500])
            plt.xlabel('Time (ms)')
            plt.ylabel('Amplitude')
            plt.title('Output Signal (Time Domain)')
            plt.grid(True)
            
            # Frequency domain
            plt.subplot(2, 2, 2)
            N = len(signal_analyze)
            window = np.blackman(N)
            windowed = signal_analyze * window
            fft_result = np.fft.fft(windowed) / N
            freqs = np.fft.fftfreq(N, 1/fs)
            psd_db = 20 * np.log10(np.abs(fft_result) + 1e-12)
            
            plt.plot(freqs[:N//2] / 1000, psd_db[:N//2])
            plt.axvline(fin / 1000, color='r', linestyle='--', label=f'Input: {fin/1000:.1f} kHz')
            plt.xlabel('Frequency (kHz)')
            plt.ylabel('Magnitude (dB)')
            plt.title(f'Output Spectrum (SNDR: {sndr_db:.1f} dB, ENOB: {enob:.1f} bits)')
            plt.legend()
            plt.grid(True)
            
            plt.tight_layout()
            plt.show()
        
        return sndr_db, enob
    
    @staticmethod
    def theoretical_enob(order: int, osr: int) -> float:
        """Calculate theoretical ENOB."""
        return SNDRAnalyzer.theoretical_enob(order, osr)

class FPGAResourceEstimator:
    """Estimate FPGA resources for different architectures."""
    
    @staticmethod
    def estimate_resources(order: int, osr: int, enable_fixed_point: bool = False) -> dict:
        """Estimate basic FPGA resources."""
        base_logic = 50 + order * 30 + int(np.log2(osr)) * 10
        base_dsp = 1 + (order - 1)
        base_memory = 32 + order * 16
        
        if enable_fixed_point:
            base_logic *= 0.8  # Fixed-point is more efficient
            
        return {
            "logic_elements": base_logic,
            "dsp_blocks": base_dsp,
            "memory_bits": base_memory,
            "fixed_point_enabled": enable_fixed_point
        }

def design_cic_eq(R1: int, N: int = 3, M: int = 1, taps: int = 21, fs_cic: float = 1.0) -> np.ndarray:
    """
    Design CIC droop equalization filter using least-squares method.
    
    Args:
        R1: CIC decimation factor
        N: Number of CIC stages
        M: CIC differential delay
        taps: Number of equalizer taps (odd)
        fs_cic: CIC output sampling rate (fs_in / R1)
    
    Returns:
        Equalizer impulse response coefficients
    """
    # Handle case where no equalization is requested
    if taps <= 0:
        return np.array([1.0])  # Unity impulse response (no filtering)
    
    # Frequency grid up to ~0.45 Nyquist
    f = np.linspace(0.0, 0.45 * fs_cic / 2, 400)
    w = 2 * np.pi * f / fs_cic
    eps = 1e-12
    
    # CIC frequency response: |H_cic(ω)| = |sin(ωRM/2) / sin(ω/2)|^N / R^N
    Hcic = (np.sin(w * R1 * M / 2 + eps) / np.sin(w / 2 + eps))**N / (R1**N)
    
    # Target response: 1/|H_cic(ω)|
    target = 1 / np.maximum(np.abs(Hcic), 1e-6)
    target /= target[0]  # Normalize DC gain
    
    # Least-squares FIR design
    L = taps
    n = np.arange(L)
    A = np.cos(np.outer(w, n - (L - 1) / 2))
    
    # Weight function emphasizing top of passband
    weight = 0.2 + 0.8 * (f / (0.45 * fs_cic / 2))
    
    # Solve weighted least-squares
    h = np.linalg.lstsq((weight[:, None] * A), (weight * target), rcond=None)[0]
    
    # Normalize for unity DC gain
    return h / np.sum(h)

def auto_factor_osr(OSR_total: int) -> Tuple[int, int, int, int]:
    """
    Automatically factor OSR into R1 and R2, and determine optimal tap counts
    for EQ and AA filters based on the factorization.
    
    Strategy (Updated for optimal performance):
    - For OSR ≤ 64: prefer single-stage (minimal CIC droop, second FIR narrows passband)
    - R1 = largest power-of-two ≤ OSR/2 (user recommendation)
    - Only enable EQ when R1 ≥ 32 (avoid over-boost for small R1)
    - EQ taps scale with R1: fewer taps for smaller R1
    - AA taps scale with R2 transition band requirements
    
    Args:
        OSR_total: Total oversampling ratio
        
    Returns:
        Tuple of (R1, R2, eq_taps, aa_taps)
    """
    if OSR_total <= 64:
        # Single stage for OSR ≤ 64: minimal CIC droop to correct,
        # second FIR unnecessarily narrows passband
        return OSR_total, 1, 0, 0
    
    # Find R1 as largest power-of-two ≤ OSR/2
    max_r1 = OSR_total // 2
    R1 = 1
    while R1 * 2 <= max_r1:
        R1 *= 2
    
    # Calculate R2 (may not be exact integer, but close)
    R2 = OSR_total // R1
    
    # Verify factorization and adjust if needed
    if R1 * R2 != OSR_total:
        # If not exact, try smaller R1 values
        for r1_candidate in [R1 // 2, R1 // 4, R1 // 8]:
            if r1_candidate >= 1 and OSR_total % r1_candidate == 0:
                R1 = r1_candidate
                R2 = OSR_total // R1
                break
        else:
            # Fallback to single stage if no good factorization
            R1 = OSR_total
            R2 = 1
    
    # Determine tap counts based on factorization
    if R2 == 1:
        # Single stage
        eq_taps = 0
        aa_taps = 0
    else:
        # EQ design: only enable when R1 ≥ 32 AND total OSR < 2048 to avoid over-boost
        if R1 >= 32 and OSR_total < 2048:
            # EQ taps: scale with R1 but use smaller counts for smaller R1
            if R1 >= 512:
                # Reduce EQ taps for very high OSR to minimize over-boost
                if OSR_total >= 1024:
                    eq_taps = 11  # Much smaller EQ for OSR=1024
                else:
                    eq_taps = 21  # Proven value for moderate OSR
            elif R1 >= 256:
                eq_taps = 17  # Reduced for medium R1
            elif R1 >= 128:
                eq_taps = 13  # Reduced for smaller R1
            elif R1 >= 64:
                eq_taps = 11  # Small EQ for R1=64
            else:  # R1 = 32
                eq_taps = 7   # Minimal EQ for R1=32
            eq_taps = eq_taps if eq_taps % 2 == 1 else eq_taps + 1  # Ensure odd
        else:
            # Skip EQ for R1 < 32 OR very high OSR (≥2048) to avoid over-boost
            eq_taps = 0
        
        # AA taps: scale with R2 but be more conservative
        if R2 <= 2:
            aa_taps = 127  # Proven value for R2=2
        elif R2 <= 4:
            aa_taps = 95   # Good for R2=3,4
        elif R2 <= 8:
            aa_taps = 63   # Sufficient for moderate R2
        elif R2 <= 16:
            aa_taps = 95   # Need more taps for higher decimation
        else:
            aa_taps = 127  # Conservative for very high R2
        aa_taps = aa_taps if aa_taps % 2 == 1 else aa_taps + 1  # Ensure odd
    
    return R1, R2, eq_taps, aa_taps


def find_maximum_stable_amplitude(architecture_class, config, 
                                 target_sndr_drop: float = 3.0) -> Dict[str, float]:
    """
    Find Maximum Stable Amplitude (MSA) for a delta-sigma architecture.
    
    MSA is the highest input amplitude before SNDR drops significantly due to
    integrator overload and instability. For 1st-order loops, MSA is typically
    around 0.5 FS, while higher-order loops have lower MSA.
    
    Args:
        architecture_class: Modulator class to test
        config: Base simulation configuration
        target_sndr_drop: SNDR drop threshold (dB) to define MSA
        
    Returns:
        Dict with MSA results and recommendations
    """
    from src.architectures import SimulationConfig
    
    # Test amplitudes from 0.1 to 0.9 FS
    test_amplitudes = np.linspace(0.1, 0.9, 17)  # 0.1, 0.15, 0.2, ..., 0.9
    sndr_results = []
    stable_results = []
    
    print(f"🔍 Finding MSA for {architecture_class.__name__}:")
    print(f"{'Amplitude':<12} {'SNDR':<8} {'Status':<12}")
    print("-" * 35)
    
    reference_sndr = None
    
    for amp in test_amplitudes:
        try:
            # Create test configuration
            test_config = SimulationConfig(
                fs=config.fs,
                osr=config.osr,
                amplitude=amp,
                rng_seed=config.rng_seed
            )
            
            # Create test signal
            t, x, fin = create_coherent_test_signal(
                test_config.fs, 1024, test_config.osr, k=7, amplitude=amp
            )
            
            # Create and test modulator
            mod = architecture_class(test_config)
            mod.reset()
            
            # Process signal
            bits = np.array([mod.process_sample(s) for s in x])
            
            # Use proper decimation filter for accurate SNDR measurement
            decim = DecimationFilter(test_config.osr, "two_stage")
            y = decim.process(bits)
            fs_out = test_config.fs / test_config.osr
            
            # Analyze SNDR
            sndr, enob = SNDRAnalyzer.analyze_sndr(y, fs_out, fin)
            
            # Set reference SNDR from low amplitude (stable region)
            if reference_sndr is None and amp <= 0.3:
                reference_sndr = sndr
            
            # Check stability
            sndr_drop = reference_sndr - sndr if reference_sndr else 0
            is_stable = sndr_drop <= target_sndr_drop and sndr > 20  # Minimum performance
            
            sndr_results.append(sndr)
            stable_results.append(is_stable)
            
            status = "✅ Stable" if is_stable else "❌ Unstable"
            print(f"{amp:<12.2f} {sndr:<8.1f} {status:<12}")
            
        except Exception as e:
            sndr_results.append(-100)
            stable_results.append(False)
            print(f"{amp:<12.2f} {'FAIL':<8} {'❌ Error':<12}")
    
    # Find MSA (highest stable amplitude)
    stable_amplitudes = test_amplitudes[np.array(stable_results)]
    msa = stable_amplitudes.max() if len(stable_amplitudes) > 0 else 0.1
    
    # Find peak SNDR in stable region
    stable_sndr_values = np.array(sndr_results)[np.array(stable_results)]
    peak_sndr = stable_sndr_values.max() if len(stable_sndr_values) > 0 else -100
    
    # Architecture-specific recommendations
    arch_name = architecture_class.__name__
    if "SousaFirstOrderRC" in arch_name or "TDC" in arch_name:
        expected_msa = 0.5  # 1st-order typically stable to ~0.5 FS
        loop_order = 1
    else:
        expected_msa = 0.3  # Higher-order loops have lower MSA
        loop_order = 2
    
    results = {
        'msa': msa,
        'peak_sndr': peak_sndr,
        'reference_sndr': reference_sndr or -100,
        'expected_msa': expected_msa,
        'loop_order': loop_order,
        'test_amplitudes': test_amplitudes.tolist(),
        'sndr_results': sndr_results,
        'stable_results': stable_results,
        'architecture': arch_name
    }
    
    # Summary
    print(f"\n📊 MSA Analysis Results:")
    print(f"   Maximum Stable Amplitude: {msa:.2f} FS")
    print(f"   Peak SNDR in stable region: {peak_sndr:.1f} dB")
    print(f"   Expected MSA for {loop_order}st-order: {expected_msa:.2f} FS")
    
    if msa >= expected_msa * 0.8:
        print("   ✅ MSA meets expectations")
    elif msa >= expected_msa * 0.6:
        print("   ⚠️  MSA below expectations but acceptable")
    else:
        print("   ❌ MSA significantly below expectations")
    
    return results


def get_safe_test_amplitude(architecture_class, config, 
                           safety_margin: float = 0.1) -> float:
    """
    Get a safe test amplitude for an architecture based on its MSA characteristics.
    
    Args:
        architecture_class: Modulator class
        config: Simulation configuration
        safety_margin: Safety margin below MSA (0.1 = 10% margin)
        
    Returns:
        Safe test amplitude (FS units)
    """
    arch_name = architecture_class.__name__
    
    # Architecture-specific MSA estimates (conservative)
    if "SousaFirstOrderRC" in arch_name:
        estimated_msa = 0.5   # 1st-order RC
    elif "TDC" in arch_name:
        estimated_msa = 0.45  # TDC-based, slightly lower due to noise
    elif "Hybrid" in arch_name:
        estimated_msa = 0.48  # Hybrid, between RC and TDC
    else:
        estimated_msa = 0.3   # Higher-order, conservative
    
    # Apply safety margin
    safe_amplitude = estimated_msa * (1.0 - safety_margin)
    
    # Cap at reasonable limits
    safe_amplitude = min(safe_amplitude, 0.6)  # Never exceed 0.6 FS
    safe_amplitude = max(safe_amplitude, 0.1)  # Never below 0.1 FS
    
    return safe_amplitude
