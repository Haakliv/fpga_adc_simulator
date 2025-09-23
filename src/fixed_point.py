"""
Fixed-point arithmetic module for bit-accurate FPGA simulation.

Implements realistic fixed-point operations with:
- Configurable word lengths and fractional bits
- Saturation and rounding modes
- Overflow detection and handling
- Bit-accurate CIC and filter operations
"""

import numpy as np
from typing import Tuple, Union, Optional
from enum import Enum

class SaturationMode(Enum):
    """Saturation behavior for overflow."""
    WRAP = "wrap"           # Modulo arithmetic (wrap around)
    SATURATE = "saturate"   # Clip to min/max values
    
class RoundingMode(Enum):
    """Rounding behavior for quantization."""
    TRUNCATE = "truncate"   # Simply drop LSBs (floor towards zero)
    ROUND = "round"         # Round to nearest (ties to even)
    ROUND_UP = "round_up"   # Ceiling (round towards +∞)

class FixedPoint:
    """
    Fixed-point number representation and arithmetic.
    
    Format: Qm.n where m = integer bits, n = fractional bits
    Word length = m + n + 1 (sign bit)
    """
    
    def __init__(self, word_length: int, fractional_bits: int, 
                 saturation_mode: SaturationMode = SaturationMode.SATURATE,
                 rounding_mode: RoundingMode = RoundingMode.ROUND):
        """
        Initialize fixed-point format.
        
        Args:
            word_length: Total number of bits including sign
            fractional_bits: Number of fractional bits
            saturation_mode: How to handle overflow
            rounding_mode: How to handle quantization
        """
        self.word_length = word_length
        self.fractional_bits = fractional_bits
        self.integer_bits = word_length - fractional_bits - 1  # -1 for sign bit
        self.saturation_mode = saturation_mode
        self.rounding_mode = rounding_mode
        
        # Calculate numerical ranges
        self.scale = 2**fractional_bits
        self.max_int = 2**(word_length-1) - 1  # Maximum integer representation
        self.min_int = -2**(word_length-1)     # Minimum integer representation
        self.max_value = self.max_int / self.scale
        self.min_value = self.min_int / self.scale
        self.resolution = 1.0 / self.scale
        
        # Overflow tracking
        self.overflow_count = 0
        self.underflow_count = 0
        
    def quantize(self, value: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Convert floating-point value to fixed-point representation.
        
        Args:
            value: Input floating-point value(s)
            
        Returns:
            Quantized fixed-point value(s)
        """
        # Convert to integer representation
        int_value = value * self.scale
        
        # Apply rounding
        if self.rounding_mode == RoundingMode.TRUNCATE:
            int_value = np.trunc(int_value)
        elif self.rounding_mode == RoundingMode.ROUND:
            int_value = np.round(int_value)
        elif self.rounding_mode == RoundingMode.ROUND_UP:
            int_value = np.ceil(int_value)
        
        # Convert to integer
        int_value = int_value.astype(np.int64) if hasattr(int_value, 'astype') else int(int_value)
        
        # Saturate / wrap
        if np.isscalar(int_value):
            iv = int_value
        else:
            iv = int_value

        if self.saturation_mode == SaturationMode.SATURATE:
            overflow_hi = iv > self.max_int
            overflow_lo = iv < self.min_int
            self.overflow_count += np.count_nonzero(overflow_hi)
            self.underflow_count += np.count_nonzero(overflow_lo)
            iv = np.clip(iv, self.min_int, self.max_int)
        else:
            # Two's-complement wrap
            iv = ((iv - self.min_int) % (self.max_int - self.min_int + 1)) + self.min_int

        return iv / self.scale
    
    def get_overflow_stats(self) -> Tuple[int, int]:
        """Get overflow and underflow counts."""
        return self.overflow_count, self.underflow_count
    
    def reset_overflow_stats(self):
        """Reset overflow counters."""
        self.overflow_count = 0
        self.underflow_count = 0
    
    def __repr__(self) -> str:
        return f"FixedPoint(Q{self.integer_bits}.{self.fractional_bits}, range=[{self.min_value:.6f}, {self.max_value:.6f}])"

class FixedPointCICDecimator:
    """
    Fixed-point CIC decimator with proper bit growth analysis.
    
    Implements realistic FPGA CIC filter with:
    - Accumulator bit growth: log2(R^N) bits per stage
    - Configurable word lengths per stage
    - Saturation and overflow handling
    - Proper scaling and quantization
    """
    
    def __init__(self, decimation_factor: int, num_stages: int = 3, 
                 input_word_length: int = 16, input_fractional_bits: int = 15,
                 accumulator_growth_bits: int = None,
                 output_word_length: int = 16, output_fractional_bits: int = 15,
                 saturation_mode: SaturationMode = SaturationMode.SATURATE,
                 rounding_mode: RoundingMode = RoundingMode.ROUND):
        """
        Initialize fixed-point CIC decimator.
        
        Args:
            decimation_factor: CIC decimation ratio R
            num_stages: Number of integrator/comb stages N
            input_word_length: Input signal word length
            input_fractional_bits: Input signal fractional bits
            accumulator_growth_bits: Extra bits for accumulator growth (auto if None)
            output_word_length: Output signal word length  
            output_fractional_bits: Output signal fractional bits
            saturation_mode: Overflow handling mode
            rounding_mode: Quantization mode
        """
        self.R = decimation_factor
        self.N = num_stages
        self.M = 1  # Differential delay
        
        # Calculate theoretical bit growth: N*log2(R*M)
        theoretical_growth = int(np.ceil(self.N * np.log2(self.R * self.M)))
        if accumulator_growth_bits is None:
            accumulator_growth_bits = theoretical_growth + 2  # Add guard bits
        
        # Fixed-point formats
        self.input_format = FixedPoint(input_word_length, input_fractional_bits, 
                                     saturation_mode, rounding_mode)
        
        # Accumulator needs more bits to handle growth
        acc_word_length = input_word_length + accumulator_growth_bits
        acc_fractional_bits = input_fractional_bits  # Keep same fractional resolution initially
        self.accumulator_format = FixedPoint(acc_word_length, acc_fractional_bits,
                                           saturation_mode, rounding_mode)
        
        self.output_format = FixedPoint(output_word_length, output_fractional_bits,
                                      saturation_mode, rounding_mode)
        
        # CIC gain and scaling
        self.cic_gain = (self.R * self.M) ** self.N
        self.gain_scaling_bits = int(np.log2(self.cic_gain))
        
        # State variables (use accumulator format for integrators)
        self.integrator_states = np.zeros(self.N)
        self.comb_delays = [np.zeros(self.M) for _ in range(self.N)]
        self.sample_count = 0
        
        # Performance tracking
        self.total_overflow_count = 0
        self.total_underflow_count = 0
        
    def reset(self):
        """Reset filter states and overflow counters."""
        self.integrator_states = np.zeros(self.N)
        self.comb_delays = [np.zeros(self.M) for _ in range(self.N)]
        self.sample_count = 0
        self.input_format.reset_overflow_stats()
        self.accumulator_format.reset_overflow_stats()
        self.output_format.reset_overflow_stats()
        self.total_overflow_count = 0
        self.total_underflow_count = 0
        
    def process(self, input_signal: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Process signal through fixed-point CIC filter.
        
        Args:
            input_signal: Input signal array
            
        Returns:
            Tuple of (output_signal, performance_stats)
        """
        output = []
        
        for sample in input_signal:
            # Quantize input to fixed-point
            sample_fp = self.input_format.quantize(sample)
            
            # Integrator stages (run at high sample rate)
            current = sample_fp
            for i in range(self.N):
                # Add to accumulator (with overflow protection)
                self.integrator_states[i] += current
                self.integrator_states[i] = self.accumulator_format.quantize(self.integrator_states[i])
                current = self.integrator_states[i]
            
            # Decimation - only process combs after R samples
            if (self.sample_count + 1) % self.R == 0:
                # Comb stages (run at decimated rate)
                comb_input = current
                
                for i in range(self.N):
                    # Get M-delayed input to this comb stage
                    delayed_sample = self.comb_delays[i][-1]  # M-1 delay
                    
                    # Comb difference: y[n] = x[n] - x[n-M]
                    comb_output = comb_input - delayed_sample
                    comb_output = self.accumulator_format.quantize(comb_output)
                    
                    # Update delay line with quantized INPUT to this comb stage
                    self.comb_delays[i][1:] = self.comb_delays[i][:-1]
                    self.comb_delays[i][0] = comb_input
                    
                    # Output of this comb becomes input to next comb
                    comb_input = comb_output
                
                # Apply gain compensation and output quantization
                # Divide by CIC gain (shift right by gain_scaling_bits for efficiency)
                scaled_output = comb_input / self.cic_gain
                final_output = self.output_format.quantize(scaled_output)
                output.append(final_output)
            
            self.sample_count += 1
        
        # Collect performance statistics
        input_overflows, input_underflows = self.input_format.get_overflow_stats()
        acc_overflows, acc_underflows = self.accumulator_format.get_overflow_stats()
        output_overflows, output_underflows = self.output_format.get_overflow_stats()
        
        self.total_overflow_count += input_overflows + acc_overflows + output_overflows
        self.total_underflow_count += input_underflows + acc_underflows + output_underflows
        
        perf_stats = {
            "input_overflows": input_overflows,
            "input_underflows": input_underflows,
            "accumulator_overflows": acc_overflows,
            "accumulator_underflows": acc_underflows,
            "output_overflows": output_overflows,
            "output_underflows": output_underflows,
            "total_overflows": self.total_overflow_count,
            "total_underflows": self.total_underflow_count,
            "theoretical_bit_growth": int(np.ceil(self.N * np.log2(self.R * self.M))),
            "actual_accumulator_bits": self.accumulator_format.word_length,
            "cic_gain": self.cic_gain,
            "gain_scaling_bits": self.gain_scaling_bits
        }
        
        return np.array(output), perf_stats

class FixedPointDecimationFilter:
    """
    Fixed-point two-stage decimation filter.
    
    Combines fixed-point CIC with FIR equalization/anti-aliasing filter.
    """
    
    def __init__(self, osr: int, 
                 input_word_length: int = 16, input_fractional_bits: int = 15,
                 cic_accumulator_growth: int = None,
                 eq_word_length: int = 18, eq_fractional_bits: int = 15,
                 output_word_length: int = 16, output_fractional_bits: int = 15,
                 use_two_stage: bool = True,
                 saturation_mode: SaturationMode = SaturationMode.SATURATE,
                 rounding_mode: RoundingMode = RoundingMode.ROUND):
        """
        Initialize fixed-point decimation filter.
        
        Args:
            osr: Oversampling ratio
            input_word_length: Input signal word length
            input_fractional_bits: Input signal fractional bits  
            cic_accumulator_growth: CIC accumulator extra bits
            eq_word_length: Equalization filter word length
            eq_fractional_bits: Equalization filter fractional bits
            output_word_length: Final output word length
            output_fractional_bits: Final output fractional bits
            use_two_stage: Enable two-stage decimation
            saturation_mode: Overflow handling
            rounding_mode: Quantization mode
        """
        self.osr = osr
        self.use_two_stage = use_two_stage
        
        # Determine decimation factors (simplified auto-factoring)
        if use_two_stage and osr >= 64:
            # Two-stage: find good factorization
            factors = []
            temp_osr = osr
            for i in [2, 3, 4, 5, 8, 16]:
                while temp_osr % i == 0:
                    factors.append(i)
                    temp_osr //= i
            if temp_osr > 1:
                factors.append(temp_osr)
            
            # Split factors roughly in half
            mid_point = len(factors) // 2
            self.R1 = int(np.prod(factors[:mid_point])) if factors[:mid_point] else 1
            self.R2 = int(np.prod(factors[mid_point:])) if factors[mid_point:] else 1
            
            # Ensure R1 * R2 = OSR
            if self.R1 * self.R2 != osr:
                self.R1 = min(32, osr)  # Limit CIC decimation 
                self.R2 = osr // self.R1
        else:
            # Single stage
            self.R1 = osr
            self.R2 = 1
        
        # Fixed-point formats
        self.input_format = FixedPoint(input_word_length, input_fractional_bits,
                                     saturation_mode, rounding_mode)
        self.eq_format = FixedPoint(eq_word_length, eq_fractional_bits,
                                  saturation_mode, rounding_mode)
        self.output_format = FixedPoint(output_word_length, output_fractional_bits,
                                      saturation_mode, rounding_mode)
        
        # Initialize CIC decimator
        self.cic_filter = FixedPointCICDecimator(
            decimation_factor=self.R1,
            num_stages=3,
            input_word_length=input_word_length,
            input_fractional_bits=input_fractional_bits,
            accumulator_growth_bits=cic_accumulator_growth,
            output_word_length=eq_word_length,  # CIC output to EQ filter
            output_fractional_bits=eq_fractional_bits,
            saturation_mode=saturation_mode,
            rounding_mode=rounding_mode
        )
        
        # Simple equalization (placeholder - would use proper FIR in real implementation)
        if self.R2 > 1:
            self.has_equalization = True
            # Simple 3-tap compensation filter
            self.eq_coeffs = np.array([0.25, 0.5, 0.25])  # Basic low-pass
        else:
            self.has_equalization = False
            self.eq_coeffs = np.array([1.0])
        
        # EQ filter state
        self.eq_delay_line = np.zeros(len(self.eq_coeffs))
        
    def reset(self):
        """Reset all filter states."""
        self.cic_filter.reset()
        self.eq_delay_line = np.zeros(len(self.eq_coeffs))
        self.input_format.reset_overflow_stats()
        self.eq_format.reset_overflow_stats()
        self.output_format.reset_overflow_stats()
        
    def process(self, input_signal: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Process signal through fixed-point decimation filter.
        
        Args:
            input_signal: Input signal array
            
        Returns:
            Tuple of (output_signal, performance_stats)
        """
        # Stage 1: CIC decimation
        cic_output, cic_stats = self.cic_filter.process(input_signal)
        
        if not self.has_equalization or self.R2 == 1:
            # Single stage - quantize to final output format
            final_output = self.output_format.quantize(cic_output)
            eq_stats = {"eq_overflows": 0, "eq_underflows": 0, "decimation_2_overflows": 0}
        else:
            # Stage 2: Equalization and final decimation
            eq_output = []
            for sample in cic_output:
                # Update delay line
                self.eq_delay_line[1:] = self.eq_delay_line[:-1]
                self.eq_delay_line[0] = sample
                
                # Apply FIR filter with fixed-point arithmetic
                fir_sum = 0.0
                for i, coeff in enumerate(self.eq_coeffs):
                    fir_sum += coeff * self.eq_delay_line[i]
                
                # Quantize FIR output
                fir_sample = self.eq_format.quantize(fir_sum)
                eq_output.append(fir_sample)
            
            # Final decimation by R2 (simple downsampling)
            if self.R2 > 1:
                eq_output = eq_output[::self.R2]
            
            # Quantize to final output format
            final_output = self.output_format.quantize(np.array(eq_output))
            
            # Collect EQ stats
            eq_overflows, eq_underflows = self.eq_format.get_overflow_stats()
            output_overflows, output_underflows = self.output_format.get_overflow_stats()
            eq_stats = {
                "eq_overflows": eq_overflows,
                "eq_underflows": eq_underflows,
                "decimation_2_overflows": output_overflows,
                "R1": self.R1,
                "R2": self.R2
            }
        
        # Combined performance statistics
        combined_stats = {**cic_stats, **eq_stats}
        combined_stats["total_samples_processed"] = len(input_signal)
        combined_stats["output_samples"] = len(final_output)
        combined_stats["effective_decimation"] = len(input_signal) / len(final_output) if len(final_output) > 0 else 0
        
        return final_output, combined_stats
