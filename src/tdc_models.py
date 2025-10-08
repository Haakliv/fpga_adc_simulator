"""
TDC (Time-to-Digital Converter) models for hybrid ΣΔ-TDC simulation.
"""

import numpy as np
from typing import Optional, Tuple


class TDCModel:
    """Base class for TDC models with non-idealities."""
    
    def __init__(self, 
                 num_taps: int = 32,
                 bin_width_ps: float = 50.0,
                 dnl_model: str = 'ideal',
                 inl_model: str = 'ideal',
                 jitter_rms_ps: float = 0.0,
                 bubble_probability: float = 0.0):
        """
        Initialize TDC model.
        
        Args:
            num_taps: Number of delay taps
            bin_width_ps: Nominal bin width in picoseconds
            dnl_model: 'ideal', 'random', or 'gradient'
            inl_model: 'ideal', 'random', or 'parabolic'
            jitter_rms_ps: RMS jitter in picoseconds
            bubble_probability: Probability of bubble errors
        """
        self.num_taps = num_taps
        self.bin_width_ps = bin_width_ps
        self.dnl_model = dnl_model
        self.inl_model = inl_model
        self.jitter_rms_ps = jitter_rms_ps
        self.bubble_probability = bubble_probability
        
        # Generate DNL and INL profiles
        self.dnl = self._generate_dnl()
        self.inl = self._generate_inl()
        
    def _generate_dnl(self) -> np.ndarray:
        """Generate DNL profile."""
        if self.dnl_model == 'ideal':
            return np.zeros(self.num_taps)
        elif self.dnl_model == 'random':
            return np.random.randn(self.num_taps) * 0.1  # ±10% variation
        elif self.dnl_model == 'gradient':
            return np.linspace(-0.2, 0.2, self.num_taps)  # Linear gradient
        else:
            return np.zeros(self.num_taps)
    
    def _generate_inl(self) -> np.ndarray:
        """Generate INL profile from DNL."""
        if self.inl_model == 'ideal':
            return np.zeros(self.num_taps)
        elif self.inl_model == 'random':
            return np.cumsum(self.dnl)
        elif self.inl_model == 'parabolic':
            x = np.linspace(-1, 1, self.num_taps)
            return 0.5 * x**2  # Parabolic bow
        else:
            return np.zeros(self.num_taps)
    
    def quantize(self, input_signal: np.ndarray) -> np.ndarray:
        """
        Quantize input signal with TDC non-idealities.
        
        Args:
            input_signal: Input signal normalized to [-1, 1]
            
        Returns:
            Quantized output with non-idealities
        """
        # Scale to TDC range
        tdc_input = (input_signal + 1) * (self.num_taps / 2)
        
        # Add jitter
        if self.jitter_rms_ps > 0:
            jitter = np.random.randn(len(input_signal)) * (self.jitter_rms_ps / self.bin_width_ps)
            tdc_input += jitter
        
        # Quantize
        quantized = np.clip(np.round(tdc_input), 0, self.num_taps - 1).astype(int)
        
        # Apply DNL/INL
        output = quantized.astype(float)
        for i, q in enumerate(quantized):
            if q < len(self.dnl):
                output[i] += self.dnl[q] + self.inl[q]
        
        # Add bubble errors
        if self.bubble_probability > 0:
            bubble_mask = np.random.rand(len(output)) < self.bubble_probability
            bubble_errors = np.random.randint(-2, 3, size=len(output))
            output[bubble_mask] += bubble_errors[bubble_mask]
        
        # Normalize back to [-1, 1]
        output = (output * 2 / self.num_taps) - 1
        
        return output


class VernieTDC(TDCModel):
    """Vernier TDC implementation with enhanced resolution."""
    
    def __init__(self, 
                 fast_delay_ps: float = 50.0,
                 slow_delay_ps: float = 55.0,
                 num_stages: int = 32,
                 **kwargs):
        """
        Initialize Vernier TDC.
        
        Args:
            fast_delay_ps: Fast delay line period
            slow_delay_ps: Slow delay line period
            num_stages: Number of Vernier stages
        """
        effective_bin = slow_delay_ps - fast_delay_ps
        super().__init__(num_taps=num_stages, bin_width_ps=effective_bin, **kwargs)
        self.fast_delay_ps = fast_delay_ps
        self.slow_delay_ps = slow_delay_ps
