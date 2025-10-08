"""
Delta-Sigma modulator architectures using python-deltasigma library.
"""

import numpy as np
from scipy import signal
import deltasigma as ds
from typing import Tuple, Optional, Dict
from .tdc_models import TDCModel


class DeltaSigmaModulator:
    """Base class for Delta-Sigma modulators."""
    
    def __init__(self, order: int, osr: int, nlev: int = 2, 
                 loop_gain: float = 1.0, quantizer_latency: int = 0):
        """
        Initialize Delta-Sigma modulator.
        
        Args:
            order: Loop filter order (1, 2, or 3)
            osr: Oversampling ratio
            nlev: Number of quantizer levels (2 for 1-bit)
            loop_gain: Loop gain coefficient (K)
            quantizer_latency: Quantizer delay in clock cycles
        """
        self.order = order
        self.osr = osr
        self.nlev = nlev
        self.loop_gain = loop_gain
        self.quantizer_latency = quantizer_latency
        
        # Create NTF (Noise Transfer Function) using deltasigma
        self.ntf = self._design_loop()
        
        # Initialize state
        self.state = np.zeros(order)
    
    def _design_loop(self):
        """Design loop filter using deltasigma library."""
        # Synthesize NTF with optimized zeros
        ntf = ds.synthesizeNTF(self.order, self.osr, opt=1)
        return ntf
    
    def simulate(self, input_signal: np.ndarray, dither_amplitude: float = 0.0) -> np.ndarray:
        """
        Simulate delta-sigma modulator using deltasigma library.
        
        Args:
            input_signal: Input signal
            dither_amplitude: Dither amplitude in LSB
            
        Returns:
            Quantized output bitstream
        """
        # Add dither if specified
        if dither_amplitude > 0:
            input_with_dither = input_signal + np.random.randn(len(input_signal)) * dither_amplitude
        else:
            input_with_dither = input_signal
        
        # Simulate using deltasigma
        v, _, _, _ = ds.simulateDSM(input_with_dither, self.ntf, nlev=self.nlev)
        
        # Apply quantizer latency if specified
        if self.quantizer_latency > 0:
            v = np.roll(v, self.quantizer_latency)
            v[:self.quantizer_latency] = 0
        
        return v
    
    def get_ntf_response(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get NTF frequency response."""
        f = np.linspace(0, 0.5, 1000)  # Normalized frequency
        z = np.exp(2j * np.pi * f)
        H = ds.evalTF(self.ntf, z)
        return f, 20 * np.log10(np.abs(H) + 1e-10)
    
    def check_stability(self) -> Dict[str, float]:
        """Check modulator stability metrics."""
        # Get NTF peak
        f = np.linspace(0, 0.5, 1000)
        z = np.exp(2j * np.pi * f)
        H = ds.evalTF(self.ntf, z)
        
        ntf_peak = np.max(np.abs(H))
        ntf_peak_db = 20 * np.log10(ntf_peak)
        
        # Check if stable (peak should be < 1.5 or 3.5 dB)
        is_stable = ntf_peak_db < 3.5
        
        return {
            'ntf_peak_db': ntf_peak_db,
            'ntf_peak_linear': ntf_peak,
            'is_stable': is_stable
        }


class RCDeltaSigma(DeltaSigmaModulator):
    """Conventional RC-based Delta-Sigma (baseline reference)."""
    
    def __init__(self, order: int, osr: int,
                 comparator_offset: float = 0.0,
                 comparator_hysteresis: float = 0.0,
                 rc_mismatch: float = 0.0,
                 **kwargs):  # Accept and ignore other kwargs
        """
        Initialize RC-based Delta-Sigma.
        
        Args:
            comparator_offset: Comparator DC offset
            comparator_hysteresis: Comparator hysteresis
            rc_mismatch: RC time constant mismatch (fraction)
        """
        # Extract loop_gain if present, otherwise default
        loop_gain = kwargs.get('loop_gain', 1.0)
        super().__init__(order, osr, nlev=2, loop_gain=loop_gain)
        
        self.comparator_offset = comparator_offset
        self.comparator_hysteresis = comparator_hysteresis
        self.rc_mismatch = rc_mismatch
    
    def simulate(self, input_signal: np.ndarray, dither_amplitude: float = 0.0) -> np.ndarray:
        """Simulate with RC non-idealities."""
        # Add comparator offset
        signal_with_offset = input_signal + self.comparator_offset
        
        # Base simulation
        output = super().simulate(signal_with_offset, dither_amplitude)
        
        # Apply hysteresis (simple model)
        if self.comparator_hysteresis > 0:
            for i in range(1, len(output)):
                if abs(signal_with_offset[i]) < self.comparator_hysteresis:
                    output[i] = output[i-1]  # Hold previous state
        
        return output


class HybridTDCDeltaSigma(DeltaSigmaModulator):
    """Hybrid ΣΔ–TDC architecture."""
    
    def __init__(self, order: int, osr: int, 
                 tdc_model: TDCModel,
                 loop_gain: float = 1.0,
                 quantizer_latency: int = 1,
                 fixed_point_bits: int = 16):
        """
        Initialize Hybrid TDC Delta-Sigma.
        
        Args:
            tdc_model: TDC model for quantization
            fixed_point_bits: Bit width for fixed-point arithmetic
        """
        super().__init__(order, osr, nlev=tdc_model.num_taps, 
                        loop_gain=loop_gain, quantizer_latency=quantizer_latency)
        
        self.tdc_model = tdc_model
        self.fixed_point_bits = fixed_point_bits
        
    def simulate(self, input_signal: np.ndarray, dither_amplitude: float = 0.0) -> np.ndarray:
        """Simulate with TDC quantization."""
        N = len(input_signal)
        output = np.zeros(N)
        state = np.zeros(self.order)
        
        # Add dither
        if dither_amplitude > 0:
            input_signal = input_signal + np.random.randn(N) * dither_amplitude
        
        # Manual simulation loop for TDC integration
        for i in range(N):
            # Loop filter (accumulator-based)
            v = input_signal[i]
            
            for j in range(self.order):
                state[j] = state[j] + v * self.loop_gain
                v = state[j]
                
                # Fixed-point saturation
                max_val = 2**(self.fixed_point_bits-1) - 1
                state[j] = np.clip(state[j], -max_val, max_val)
            
            # TDC quantization
            output[i] = self.tdc_model.quantize(np.array([v]))[0]
            
            # Feedback
            for j in range(self.order-1, -1, -1):
                state[j] = state[j] - output[i]
        
        # Apply quantizer latency
        if self.quantizer_latency > 0:
            output = np.roll(output, self.quantizer_latency)
            output[:self.quantizer_latency] = 0
        
        return output


class MultibitDeltaSigma(DeltaSigmaModulator):
    """Multi-bit Delta-Sigma modulator."""
    
    def __init__(self, order: int, osr: int, num_bits: int = 3, **kwargs):
        """
        Initialize multi-bit Delta-Sigma.
        
        Args:
            num_bits: Number of quantizer bits
        """
        nlev = 2**num_bits
        super().__init__(order, osr, nlev=nlev, **kwargs)
        self.num_bits = num_bits


def create_modulator(arch_type: str, order: int, osr: int, **kwargs) -> DeltaSigmaModulator:
    """
    Factory function to create modulators.
    
    Args:
        arch_type: 'RC', 'Hybrid-TDC', or 'Multibit'
        order: Loop order
        osr: Oversampling ratio
        **kwargs: Additional parameters
        
    Returns:
        DeltaSigmaModulator instance
    """
    if arch_type == 'RC':
        return RCDeltaSigma(order, osr, **kwargs)
    elif arch_type == 'Hybrid-TDC':
        return HybridTDCDeltaSigma(order, osr, **kwargs)
    elif arch_type == 'Multibit':
        return MultibitDeltaSigma(order, osr, **kwargs)
    else:
        raise ValueError(f"Unknown architecture type: {arch_type}")
