"""
Signal generation utilities.
"""

import numpy as np
from typing import Tuple


def generate_sine(frequency: float, fs: float, duration: float, 
                 amplitude_dbfs: float = -6.0, phase: float = 0.0) -> np.ndarray:
    """
    Generate sine wave signal.
    
    Args:
        frequency: Signal frequency in Hz
        fs: Sampling frequency in Hz
        duration: Duration in seconds
        amplitude_dbfs: Amplitude in dBFS (0 dBFS = full scale)
        phase: Phase in radians
        
    Returns:
        Sine wave signal
    """
    num_samples = int(duration * fs)
    t = np.arange(num_samples) / fs
    
    # Convert dBFS to linear amplitude
    amplitude = 10**(amplitude_dbfs / 20)
    
    signal = amplitude * np.sin(2 * np.pi * frequency * t + phase)
    
    return signal


def generate_two_tone(f1: float, f2: float, fs: float, duration: float,
                     amplitude_dbfs: float = -6.0) -> np.ndarray:
    """
    Generate two-tone signal for IMD testing.
    
    Args:
        f1: First frequency in Hz
        f2: Second frequency in Hz
        fs: Sampling frequency in Hz
        duration: Duration in seconds
        amplitude_dbfs: Amplitude per tone in dBFS
        
    Returns:
        Two-tone signal
    """
    num_samples = int(duration * fs)
    t = np.arange(num_samples) / fs
    
    # Convert dBFS to linear amplitude (per tone)
    amplitude = 10**(amplitude_dbfs / 20)
    
    signal = (amplitude * np.sin(2 * np.pi * f1 * t) + 
             amplitude * np.sin(2 * np.pi * f2 * t)) / 2
    
    return signal


def generate_step(fs: float, duration: float, step_time: float = 0.5,
                 amplitude: float = 0.5) -> Tuple[np.ndarray, int]:
    """
    Generate step signal.
    
    Args:
        fs: Sampling frequency in Hz
        duration: Duration in seconds
        step_time: Time of step in seconds
        amplitude: Step amplitude
        
    Returns:
        (Step signal, step sample index)
    """
    num_samples = int(duration * fs)
    step_idx = int(step_time * fs)
    
    signal = np.zeros(num_samples)
    signal[step_idx:] = amplitude
    
    return signal, step_idx


def generate_ramp(fs: float, duration: float, 
                 start_value: float = -1.0, end_value: float = 1.0) -> np.ndarray:
    """
    Generate linear ramp signal for INL/DNL testing.
    
    Args:
        fs: Sampling frequency in Hz
        duration: Duration in seconds
        start_value: Starting value
        end_value: Ending value
        
    Returns:
        Ramp signal
    """
    num_samples = int(duration * fs)
    signal = np.linspace(start_value, end_value, num_samples)
    
    return signal


def add_clock_jitter(signal: np.ndarray, fs: float, jitter_rms_ps: float) -> np.ndarray:
    """
    Add clock jitter to signal.
    
    Args:
        signal: Input signal
        fs: Sampling frequency in Hz
        jitter_rms_ps: RMS jitter in picoseconds
        
    Returns:
        Signal with jitter
    """
    num_samples = len(signal)
    
    # Convert jitter to fraction of sample period
    Ts = 1 / fs  # Sample period in seconds
    jitter_fraction = (jitter_rms_ps * 1e-12) / Ts
    
    # Generate jitter
    jitter = np.random.randn(num_samples) * jitter_fraction
    
    # Apply jitter by resampling with time offset
    t_ideal = np.arange(num_samples)
    t_jittered = t_ideal + jitter * num_samples
    
    # Interpolate
    signal_jittered = np.interp(t_jittered, t_ideal, signal, 
                                left=signal[0], right=signal[-1])
    
    return signal_jittered


def generate_multitone(frequencies: list, fs: float, duration: float,
                       amplitude_dbfs: float = -6.0) -> np.ndarray:
    """
    Generate multitone signal.
    
    Args:
        frequencies: List of frequencies in Hz
        fs: Sampling frequency in Hz
        duration: Duration in seconds
        amplitude_dbfs: Total amplitude in dBFS
        
    Returns:
        Multitone signal
    """
    num_samples = int(duration * fs)
    t = np.arange(num_samples) / fs
    
    # Convert dBFS to linear amplitude
    amplitude = 10**(amplitude_dbfs / 20)
    
    # Generate and sum all tones
    signal = np.zeros(num_samples)
    for f in frequencies:
        signal += np.sin(2 * np.pi * f * t)
    
    # Normalize
    signal = signal / len(frequencies) * amplitude
    
    return signal


def add_awgn(signal: np.ndarray, snr_db: float) -> np.ndarray:
    """
    Add additive white Gaussian noise.
    
    Args:
        signal: Input signal
        snr_db: Desired SNR in dB
        
    Returns:
        Signal with noise
    """
    # Calculate signal power
    signal_power = np.mean(signal**2)
    
    # Calculate noise power
    noise_power = signal_power / (10**(snr_db / 10))
    
    # Generate noise
    noise = np.random.randn(len(signal)) * np.sqrt(noise_power)
    
    return signal + noise
