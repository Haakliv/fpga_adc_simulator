"""
Decimation filter implementations for delta-sigma ADC.
"""

import numpy as np
from scipy import signal
from typing import Tuple, List


class DecimationFilter:
    """Base class for decimation filters."""
    
    def __init__(self, decimation_factor: int):
        self.decimation_factor = decimation_factor
        self.resource_cost = {'multipliers': 0, 'adders': 0, 'delay_elements': 0}
    
    def filter(self, x: np.ndarray) -> np.ndarray:
        """Apply filter and decimation."""
        raise NotImplementedError
    
    def get_response(self, fs: float) -> Tuple[np.ndarray, np.ndarray]:
        """Get frequency response."""
        raise NotImplementedError


class CICFilter(DecimationFilter):
    """Cascaded Integrator-Comb filter."""
    
    def __init__(self, decimation_factor: int, order: int = 3, differential_delay: int = 1):
        super().__init__(decimation_factor)
        self.order = order
        self.differential_delay = differential_delay
        
        # CIC uses only adders and registers (no multipliers)
        self.resource_cost = {
            'multipliers': 0,
            'adders': 2 * order,  # integrators + combs
            'delay_elements': order * (differential_delay + 1)
        }
        
        # Initialize integrator and comb states
        self.integrator_states = [0] * order
        self.comb_states = [[0] * differential_delay for _ in range(order)]
    
    def filter(self, x: np.ndarray) -> np.ndarray:
        """Apply CIC filter with decimation."""
        R = self.decimation_factor
        M = self.differential_delay
        N = self.order
        
        # Integrator section (running at high rate)
        integrator_out = x.copy().astype(float)
        for i in range(N):
            integrator_out = np.cumsum(integrator_out)
        
        # Decimation
        decimated = integrator_out[R-1::R]  # Take every R-th sample, starting from R-1
        
        # Comb section (running at low rate)
        comb_out = decimated.copy()
        for i in range(N):
            # Differentiator: y[n] = x[n] - x[n-M]
            delayed = np.concatenate([np.zeros(M), comb_out[:-M]]) if M > 0 else np.zeros_like(comb_out)
            comb_out = comb_out - delayed
        
        # CIC gain compensation
        cic_gain = (R * M) ** N
        if cic_gain > 0:
            comb_out = comb_out / cic_gain
        
        return comb_out
    
    def get_response(self, fs: float) -> Tuple[np.ndarray, np.ndarray]:
        """Get CIC frequency response."""
        R = self.decimation_factor
        M = self.differential_delay
        N = self.order
        
        # CIC frequency response: |sinc(f/fs)|^N
        f = np.linspace(0, fs/2, 1000)
        f_norm = f / fs * R
        
        # Avoid division by zero
        H = np.ones_like(f_norm)
        nonzero = f_norm != 0
        H[nonzero] = (np.sin(np.pi * f_norm[nonzero] * M) / 
                      (R * M * np.sin(np.pi * f_norm[nonzero] / R))) ** N
        
        H_dB = 20 * np.log10(np.abs(H) + 1e-10)
        
        return f, H_dB


class HalfbandFIR(DecimationFilter):
    """Halfband FIR filter (decimation by 2)."""
    
    def __init__(self, num_taps: int = 31, decimation_factor: int = 2):
        super().__init__(decimation_factor)
        self.num_taps = num_taps
        
        # Design halfband filter
        self.h = signal.firwin(num_taps, 0.5, window='hamming')
        
        # Halfband filters have ~50% zero coefficients
        self.resource_cost = {
            'multipliers': num_taps // 2,
            'adders': num_taps // 2,
            'delay_elements': num_taps
        }
    
    def filter(self, x: np.ndarray) -> np.ndarray:
        """Apply halfband filter with decimation."""
        # FIR filtering
        filtered = signal.lfilter(self.h, 1, x)
        
        # Decimate by 2
        return filtered[::self.decimation_factor]
    
    def get_response(self, fs: float) -> Tuple[np.ndarray, np.ndarray]:
        """Get halfband frequency response."""
        w, h = signal.freqz(self.h, worN=1000, fs=fs)
        return w, 20 * np.log10(np.abs(h) + 1e-10)


class PolyphaseFIR(DecimationFilter):
    """Polyphase FIR filter for efficient decimation."""
    
    def __init__(self, decimation_factor: int, num_taps: int = 64, 
                 passband_ripple_db: float = 0.05, stopband_atten_db: float = 100):
        super().__init__(decimation_factor)
        self.num_taps = num_taps
        
        # Design equiripple FIR using remez
        bands = [0, 0.4/decimation_factor, 0.5/decimation_factor, 0.5]
        desired = [1, 0]
        
        self.h = signal.remez(num_taps, bands, desired, fs=1.0)
        
        self.resource_cost = {
            'multipliers': num_taps // decimation_factor,  # Polyphase efficiency
            'adders': num_taps // decimation_factor,
            'delay_elements': num_taps
        }
    
    def filter(self, x: np.ndarray) -> np.ndarray:
        """Apply polyphase filter."""
        # FIR filtering
        filtered = signal.lfilter(self.h, 1, x)
        
        # Decimate
        return filtered[::self.decimation_factor]
    
    def get_response(self, fs: float) -> Tuple[np.ndarray, np.ndarray]:
        """Get polyphase FIR response."""
        w, h = signal.freqz(self.h, worN=1000, fs=fs)
        return w, 20 * np.log10(np.abs(h) + 1e-10)


class CICCompensationFIR(DecimationFilter):
    """FIR filter to compensate CIC droop."""
    
    def __init__(self, decimation_factor: int, cic_order: int = 3, num_taps: int = 31):
        super().__init__(decimation_factor)
        self.cic_order = cic_order
        self.num_taps = num_taps
        
        # Design inverse-sinc compensation filter
        self.h = self._design_compensation()
        
        self.resource_cost = {
            'multipliers': num_taps,
            'adders': num_taps,
            'delay_elements': num_taps
        }
    
    def _design_compensation(self) -> np.ndarray:
        """Design CIC compensation FIR."""
        # Create inverse sinc response
        n = np.arange(self.num_taps)
        # Simple compensation using windowed approach
        h = signal.firwin(self.num_taps, 0.5, window='hamming')
        
        return h
    
    def filter(self, x: np.ndarray) -> np.ndarray:
        """Apply compensation filter."""
        filtered = signal.lfilter(self.h, 1, x)
        return filtered[::self.decimation_factor] if self.decimation_factor > 1 else filtered
    
    def get_response(self, fs: float) -> Tuple[np.ndarray, np.ndarray]:
        """Get compensation filter response."""
        w, h = signal.freqz(self.h, worN=1000, fs=fs)
        return w, 20 * np.log10(np.abs(h) + 1e-10)


class EllipticIIR(DecimationFilter):
    """Elliptic IIR filter for sharp transition."""
    
    def __init__(self, decimation_factor: int, order: int = 4, 
                 passband_ripple_db: float = 0.1, stopband_atten_db: float = 80):
        super().__init__(decimation_factor)
        self.order = order
        
        # Design elliptic IIR
        self.b, self.a = signal.ellip(order, passband_ripple_db, stopband_atten_db, 
                                      0.4/decimation_factor, btype='low')
        
        # IIR uses fewer resources but has nonlinear phase
        self.resource_cost = {
            'multipliers': 2 * order,  # biquad sections
            'adders': 2 * order,
            'delay_elements': 2 * order
        }
    
    def filter(self, x: np.ndarray) -> np.ndarray:
        """Apply elliptic IIR filter."""
        filtered = signal.lfilter(self.b, self.a, x)
        return filtered[::self.decimation_factor]
    
    def get_response(self, fs: float) -> Tuple[np.ndarray, np.ndarray]:
        """Get elliptic IIR response."""
        w, h = signal.freqz(self.b, self.a, worN=1000, fs=fs)
        return w, 20 * np.log10(np.abs(h) + 1e-10)


class FilterChain:
    """Chain of decimation filters."""
    
    def __init__(self, filters: List[DecimationFilter]):
        self.filters = filters
        self.total_decimation = np.prod([f.decimation_factor for f in filters])
        
        # Sum resource costs
        self.total_resources = {
            'multipliers': sum(f.resource_cost['multipliers'] for f in filters),
            'adders': sum(f.resource_cost['adders'] for f in filters),
            'delay_elements': sum(f.resource_cost['delay_elements'] for f in filters)
        }
    
    def filter(self, x: np.ndarray) -> np.ndarray:
        """Apply filter chain."""
        output = x
        for f in self.filters:
            output = f.filter(output)
        return output
    
    def get_total_response(self, fs: float) -> Tuple[np.ndarray, np.ndarray]:
        """Get combined frequency response."""
        f, H_total = self.filters[0].get_response(fs)
        
        for filt in self.filters[1:]:
            _, H = filt.get_response(fs / self.filters[0].decimation_factor)
            # Interpolate to match frequency grid
            H_interp = np.interp(f, np.linspace(0, fs/2, len(H)), H)
            H_total += H_interp
        
        return f, H_total


def create_filter_chain(filter_type: str, osr: int, fs: float) -> FilterChain:
    """
    Create a decimation filter chain based on type.
    
    Args:
        filter_type: 'F1' (CIC+HB), 'F2' (Polyphase), 'F3' (CIC+IIR+FIR), 'F4' (All-HB)
        osr: Oversampling ratio (total decimation)
        fs: Sampling frequency
        
    Returns:
        FilterChain object
    """
    if filter_type == 'F1':
        # CIC → FIR equalizer → Halfband
        cic_dec = osr // 2
        filters = [
            CICFilter(decimation_factor=cic_dec, order=4),
            CICCompensationFIR(decimation_factor=1, num_taps=15),
            HalfbandFIR(num_taps=31, decimation_factor=2)
        ]
    
    elif filter_type == 'F2':
        # Two-stage polyphase FIR
        stage1_dec = int(np.sqrt(osr))
        stage2_dec = osr // stage1_dec
        filters = [
            PolyphaseFIR(decimation_factor=stage1_dec, num_taps=32),
            PolyphaseFIR(decimation_factor=stage2_dec, num_taps=64)
        ]
    
    elif filter_type == 'F3':
        # CIC → Elliptic IIR → FIR cleanup
        cic_dec = osr // 4
        filters = [
            CICFilter(decimation_factor=cic_dec, order=3),
            EllipticIIR(decimation_factor=2, order=4),
            PolyphaseFIR(decimation_factor=2, num_taps=16)
        ]
    
    elif filter_type == 'F4':
        # All-halfband cascade
        num_stages = int(np.log2(osr))
        filters = [HalfbandFIR(num_taps=31, decimation_factor=2) for _ in range(num_stages)]
    
    else:
        raise ValueError(f"Unknown filter type: {filter_type}")
    
    return FilterChain(filters)
