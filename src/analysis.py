"""
Performance analysis and metrics calculation.
"""

import numpy as np
from scipy import signal
from typing import Dict, Tuple


def calculate_fft_spectrum(data: np.ndarray, fs: float, window: str = 'blackmanharris') -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate FFT spectrum with windowing.
    
    Args:
        data: Time-domain signal
        fs: Sampling frequency
        window: Window type
        
    Returns:
        (frequencies, spectrum in dB)
    """
    N = len(data)
    
    # Apply window
    if window == 'blackmanharris':
        w = signal.blackmanharris(N)
    elif window == 'hann':
        w = signal.hann(N)
    else:
        w = np.ones(N)
    
    # Windowing and FFT
    windowed = data * w
    spectrum = np.fft.fft(windowed, N) / N
    
    # Convert to single-sided spectrum
    spectrum = spectrum[:N//2]
    freqs = np.fft.fftfreq(N, 1/fs)[:N//2]
    
    # Convert to dB
    magnitude_db = 20 * np.log10(np.abs(spectrum) + 1e-10)
    
    # Compensate for window power loss
    window_power = np.mean(w**2)
    magnitude_db += 10 * np.log10(1 / window_power)
    
    return freqs, magnitude_db


def calculate_snr(spectrum_db: np.ndarray, signal_bin: int, exclude_dc: bool = True) -> float:
    """
    Calculate Signal-to-Noise Ratio.
    
    Args:
        spectrum_db: Spectrum in dB
        signal_bin: Bin index of signal
        exclude_dc: Exclude DC from noise calculation
        
    Returns:
        SNR in dB
    """
    # Convert back to linear
    spectrum_linear = 10**(spectrum_db / 20)
    
    # Signal power
    signal_power = spectrum_linear[signal_bin]**2
    
    # Noise power (all bins except signal and harmonics)
    noise_mask = np.ones(len(spectrum_linear), dtype=bool)
    noise_mask[signal_bin] = False
    
    # Exclude harmonics (up to 10th)
    for h in range(2, 11):
        harmonic_bin = signal_bin * h
        if harmonic_bin < len(noise_mask):
            noise_mask[harmonic_bin] = False
    
    if exclude_dc:
        noise_mask[0] = False
    
    noise_power = np.sum(spectrum_linear[noise_mask]**2)
    
    # SNR in dB
    snr = 10 * np.log10(signal_power / noise_power)
    
    return snr


def calculate_thd(spectrum_db: np.ndarray, signal_bin: int, num_harmonics: int = 10) -> float:
    """
    Calculate Total Harmonic Distortion.
    
    Args:
        spectrum_db: Spectrum in dB
        signal_bin: Bin index of fundamental
        num_harmonics: Number of harmonics to include
        
    Returns:
        THD in dB
    """
    spectrum_linear = 10**(spectrum_db / 20)
    
    # Fundamental power
    fundamental_power = spectrum_linear[signal_bin]**2
    
    # Harmonic powers
    harmonic_power = 0
    for h in range(2, num_harmonics + 1):
        harmonic_bin = signal_bin * h
        if harmonic_bin < len(spectrum_linear):
            harmonic_power += spectrum_linear[harmonic_bin]**2
    
    # THD in dB
    thd = 10 * np.log10(harmonic_power / fundamental_power)
    
    return thd


def calculate_sinad(spectrum_db: np.ndarray, signal_bin: int) -> float:
    """
    Calculate Signal-to-Noise-and-Distortion Ratio.
    
    Args:
        spectrum_db: Spectrum in dB
        signal_bin: Bin index of signal
        
    Returns:
        SINAD in dB
    """
    spectrum_linear = 10**(spectrum_db / 20)
    
    # Signal power
    signal_power = spectrum_linear[signal_bin]**2
    
    # Noise + distortion power (everything except signal)
    nad_mask = np.ones(len(spectrum_linear), dtype=bool)
    nad_mask[signal_bin] = False
    nad_mask[0] = False  # Exclude DC
    
    nad_power = np.sum(spectrum_linear[nad_mask]**2)
    
    # SINAD in dB
    sinad = 10 * np.log10(signal_power / nad_power)
    
    return sinad


def calculate_enob(sinad_db: float) -> float:
    """
    Calculate Effective Number of Bits from SINAD.
    
    ENOB = (SINAD - 1.76) / 6.02
    
    Args:
        sinad_db: SINAD in dB
        
    Returns:
        ENOB in bits
    """
    return (sinad_db - 1.76) / 6.02


def calculate_sfdr(spectrum_db: np.ndarray, signal_bin: int) -> float:
    """
    Calculate Spurious-Free Dynamic Range.
    
    Args:
        spectrum_db: Spectrum in dB
        signal_bin: Bin index of signal
        
    Returns:
        SFDR in dB
    """
    # Signal level
    signal_level = spectrum_db[signal_bin]
    
    # Find maximum spur (excluding signal and DC)
    spur_spectrum = spectrum_db.copy()
    spur_spectrum[signal_bin] = -np.inf
    spur_spectrum[0] = -np.inf
    
    max_spur = np.max(spur_spectrum)
    
    # SFDR
    sfdr = signal_level - max_spur
    
    return sfdr


def detect_idle_tones(spectrum_db: np.ndarray, signal_bin: int, threshold_db: float = -100) -> Dict:
    """
    Detect idle tones in the spectrum.
    
    Args:
        spectrum_db: Spectrum in dB
        signal_bin: Bin index of signal
        threshold_db: Threshold for tone detection
        
    Returns:
        Dictionary with idle tone information
    """
    # Exclude signal bin and harmonics
    tone_spectrum = spectrum_db.copy()
    tone_spectrum[signal_bin] = -np.inf
    
    for h in range(2, 11):
        harmonic_bin = signal_bin * h
        if harmonic_bin < len(tone_spectrum):
            tone_spectrum[harmonic_bin] = -np.inf
    
    # Find peaks above threshold
    peaks, _ = signal.find_peaks(tone_spectrum, height=threshold_db)
    
    if len(peaks) > 0:
        peak_levels = tone_spectrum[peaks]
        max_tone_idx = np.argmax(peak_levels)
        max_tone_level = peak_levels[max_tone_idx]
        max_tone_bin = peaks[max_tone_idx]
    else:
        max_tone_level = -np.inf
        max_tone_bin = 0
    
    return {
        'num_tones': len(peaks),
        'max_tone_level_db': max_tone_level,
        'max_tone_bin': max_tone_bin,
        'tone_bins': peaks.tolist()
    }


def analyze_spectrum(output: np.ndarray, input_freq: float, fs: float, 
                     input_amplitude_dbfs: float = -6.0) -> Dict:
    """
    Comprehensive spectrum analysis.
    
    Args:
        output: Output signal from ADC
        input_freq: Input signal frequency
        fs: Sampling frequency
        input_amplitude_dbfs: Input amplitude in dBFS
        
    Returns:
        Dictionary with all performance metrics
    """
    # Calculate spectrum
    freqs, spectrum_db = calculate_fft_spectrum(output, fs)
    
    # Find signal bin
    signal_bin = int(np.round(input_freq / fs * len(output)))
    signal_bin = min(signal_bin, len(spectrum_db) - 1)
    
    # Calculate all metrics
    snr = calculate_snr(spectrum_db, signal_bin)
    thd = calculate_thd(spectrum_db, signal_bin)
    sinad = calculate_sinad(spectrum_db, signal_bin)
    enob = calculate_enob(sinad)
    sfdr = calculate_sfdr(spectrum_db, signal_bin)
    idle_tones = detect_idle_tones(spectrum_db, signal_bin)
    
    return {
        'SNR_dB': snr,
        'THD_dB': thd,
        'SINAD_dB': sinad,
        'ENOB': enob,
        'SFDR_dB': sfdr,
        'signal_bin': signal_bin,
        'signal_freq_actual': freqs[signal_bin],
        'input_amplitude_dbfs': input_amplitude_dbfs,
        'idle_tones': idle_tones,
        'freqs': freqs,
        'spectrum_db': spectrum_db
    }


def analyze_step_response(output: np.ndarray, step_time: int) -> Dict:
    """
    Analyze step response for settling time and overshoot.
    
    Args:
        output: Output signal
        step_time: Sample index where step occurs
        
    Returns:
        Dictionary with step response metrics
    """
    # Get steady-state value (last 10% of data)
    steady_state = np.mean(output[int(0.9*len(output)):])
    
    # Find settling time (within 1% of final value)
    threshold = 0.01 * abs(steady_state)
    settled = np.where(np.abs(output[step_time:] - steady_state) < threshold)[0]
    
    if len(settled) > 0:
        settling_time = settled[0]
    else:
        settling_time = len(output) - step_time
    
    # Find overshoot
    overshoot = (np.max(output[step_time:]) - steady_state) / steady_state * 100
    
    return {
        'settling_time_samples': settling_time,
        'overshoot_percent': overshoot,
        'steady_state_value': steady_state
    }


def calculate_inl_dnl(output: np.ndarray, num_levels: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate INL and DNL from ADC output.
    
    Args:
        output: ADC output codes
        num_levels: Number of quantization levels
        
    Returns:
        (INL array, DNL array) in LSB
    """
    # Create histogram
    hist, bin_edges = np.histogram(output, bins=num_levels, range=(-1, 1))
    
    # Ideal bin width
    ideal_width = len(output) / num_levels
    
    # Calculate DNL
    dnl = (hist - ideal_width) / ideal_width
    
    # Calculate INL (cumulative DNL)
    inl = np.cumsum(dnl)
    
    return inl, dnl
