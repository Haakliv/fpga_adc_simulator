import numpy as np
from typing import Tuple, Union
from enum import Enum

class SaturationMode(Enum):
    WRAP = "wrap"           # Modulo arithmetic (wrap around)
    SATURATE = "saturate"   # Clip to min/max values
    
class RoundingMode(Enum):
    TRUNCATE = "truncate"   # Simply drop LSBs (floor towards zero)
    ROUND = "round"         # Round to nearest (ties to even)
    ROUND_UP = "round_up"   # Ceiling (round towards +∞)

class FixedPoint:
    def __init__(self, word_length: int, fractional_bits: int,
                 saturation_mode: SaturationMode = SaturationMode.SATURATE,
                 rounding_mode: RoundingMode = RoundingMode.ROUND):
        if word_length < 2 or fractional_bits < 0 or word_length <= fractional_bits + 1:
            raise ValueError("Illegal Q format: need at least 1 sign + integer + fractional bits")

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

    def _quantize_to_int(self, value: Union[float, np.ndarray]) -> Union[int, np.ndarray]:
        value_arr = np.asarray(value, dtype=np.float64)
        is_scalar = value_arr.ndim == 0

        int_value = value_arr * self.scale

        if self.rounding_mode == RoundingMode.TRUNCATE:
            int_value = np.trunc(int_value)
        elif self.rounding_mode == RoundingMode.ROUND:
            int_value = np.round(int_value)
        elif self.rounding_mode == RoundingMode.ROUND_UP:
            int_value = np.ceil(int_value)

        int_value = np.asarray(int_value, dtype=np.int64)

        if self.saturation_mode == SaturationMode.SATURATE:
            overflow_hi = int_value > self.max_int
            overflow_lo = int_value < self.min_int
            self.overflow_count += int(np.count_nonzero(overflow_hi))
            self.underflow_count += int(np.count_nonzero(overflow_lo))
            int_value = np.clip(int_value, self.min_int, self.max_int)
        else:
            overflow_hi = int_value > self.max_int
            overflow_lo = int_value < self.min_int
            self.overflow_count += int(np.count_nonzero(overflow_hi))
            self.underflow_count += int(np.count_nonzero(overflow_lo))
            span = self.max_int - self.min_int + 1
            int_value = ((int_value - self.min_int) % span) + self.min_int

        if is_scalar:
            return int(int_value)
        return int_value

    def to_int(self, value: Union[float, np.ndarray]) -> Union[int, np.ndarray]:
        return self._quantize_to_int(value)

    def from_int(self, iv: Union[int, np.ndarray]) -> Union[float, np.ndarray]:
        iv_array = np.asarray(iv, dtype=np.int64)
        result = iv_array.astype(np.float64) / self.scale
        if iv_array.ndim == 0:
            return float(result)
        return result

    def quantize(self, value: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        iv = self._quantize_to_int(value)
        if isinstance(iv, np.ndarray):
            return iv.astype(np.float64) / self.scale
        return float(iv) / self.scale
    
    def get_overflow_stats(self) -> Tuple[int, int]:
        return self.overflow_count, self.underflow_count
    
    def reset_overflow_stats(self):
        self.overflow_count = 0
        self.underflow_count = 0
    
    def __repr__(self) -> str:
        return f"FixedPoint(Q{self.integer_bits}.{self.fractional_bits}, range=[{self.min_value:.6f}, {self.max_value:.6f}])"

class FixedPointCICDecimator:
    def __init__(self, decimation_factor: int, num_stages: int = 3, 
                 input_word_length: int = 16, input_fractional_bits: int = 15,
                 accumulator_growth_bits: int = None,
                 output_word_length: int = 16, output_fractional_bits: int = 15,
                 saturation_mode: SaturationMode = SaturationMode.SATURATE,
                 rounding_mode: RoundingMode = RoundingMode.ROUND):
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
        self.cic_gain = float((self.R * self.M) ** self.N)
        if self.cic_gain > 0:
            self.approx_gain_shift = int(np.floor(np.log2(self.cic_gain)))
            self.approx_gain_scale = self.cic_gain / (2 ** self.approx_gain_shift)
        else:
            self.approx_gain_shift = 0
            self.approx_gain_scale = 1.0

        # State variables (use accumulator integer domain for integrators/comb)
        self.integrator_states = np.zeros(self.N, dtype=np.int64)
        self.comb_delays = [np.zeros(self.M, dtype=np.int64) for _ in range(self.N)]
        self.sample_count = 0
        self.integrator_peak_abs = 0
        
        # Performance tracking
        self.total_overflow_count = 0
        self.total_underflow_count = 0
        
    def reset(self):
        self.integrator_states = np.zeros(self.N, dtype=np.int64)
        self.comb_delays = [np.zeros(self.M, dtype=np.int64) for _ in range(self.N)]
        self.sample_count = 0
        self.integrator_peak_abs = 0
        self.input_format.reset_overflow_stats()
        self.accumulator_format.reset_overflow_stats()
        self.output_format.reset_overflow_stats()
        self.total_overflow_count = 0
        self.total_underflow_count = 0
        
    def process(self, input_signal: np.ndarray) -> Tuple[np.ndarray, dict]:
        output = []

        hi = self.accumulator_format.max_int
        lo = self.accumulator_format.min_int
        span = hi - lo + 1

        for sample in input_signal:
            sample_iv = self.input_format.to_int(sample)

            current = sample_iv
            for i in range(self.N):
                acc_val = int(self.integrator_states[i] + current)

                if self.accumulator_format.saturation_mode == SaturationMode.SATURATE:
                    if acc_val > hi:
                        self.accumulator_format.overflow_count += 1
                    if acc_val < lo:
                        self.accumulator_format.underflow_count += 1
                    acc_val = min(max(acc_val, lo), hi)
                else:
                    if acc_val > hi:
                        self.accumulator_format.overflow_count += 1
                    if acc_val < lo:
                        self.accumulator_format.underflow_count += 1
                    acc_val = ((acc_val - lo) % span) + lo

                self.integrator_states[i] = acc_val
                current = acc_val

                current_abs = abs(acc_val)
                if current_abs > self.integrator_peak_abs:
                    self.integrator_peak_abs = current_abs

            if (self.sample_count + 1) % self.R == 0:
                comb_input = current

                for i in range(self.N):
                    delayed_sample = int(self.comb_delays[i][-1])
                    comb_output = comb_input - delayed_sample

                    if self.accumulator_format.saturation_mode == SaturationMode.SATURATE:
                        if comb_output > hi:
                            self.accumulator_format.overflow_count += 1
                        if comb_output < lo:
                            self.accumulator_format.underflow_count += 1
                        comb_output = min(max(comb_output, lo), hi)
                    else:
                        if comb_output > hi:
                            self.accumulator_format.overflow_count += 1
                        if comb_output < lo:
                            self.accumulator_format.underflow_count += 1
                        comb_output = ((comb_output - lo) % span) + lo

                    self.comb_delays[i][1:] = self.comb_delays[i][:-1]
                    self.comb_delays[i][0] = comb_input

                    comb_input = comb_output

                scaled_output = self.accumulator_format.from_int(comb_input) / self.cic_gain
                final_output = float(self.output_format.quantize(scaled_output))
                output.append(final_output)

            self.sample_count += 1

        # Collect performance statistics
        input_overflows, input_underflows = self.input_format.get_overflow_stats()
        acc_overflows, acc_underflows = self.accumulator_format.get_overflow_stats()
        output_overflows, output_underflows = self.output_format.get_overflow_stats()
        
        self.total_overflow_count += input_overflows + acc_overflows + output_overflows
        self.total_underflow_count += input_underflows + acc_underflows + output_underflows
        
        peak_abs = max(1, int(self.integrator_peak_abs))
        bits_used = int(np.ceil(np.log2(peak_abs))) + 1  # +sign bit
        headroom = self.accumulator_format.word_length - bits_used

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
            "gain_scaling_bits": self.approx_gain_shift,
            "acc_headroom_bits": headroom
        }

        return np.asarray(output, dtype=np.float64), perf_stats

class FixedPointDecimationFilter:
    def __init__(self, osr: int, 
                 input_word_length: int = 16, input_fractional_bits: int = 15,
                 cic_accumulator_growth: int = None,
                 eq_word_length: int = 18, eq_fractional_bits: int = 15,
                 output_word_length: int = 16, output_fractional_bits: int = 15,
                 use_two_stage: bool = True,
                 saturation_mode: SaturationMode = SaturationMode.SATURATE,
                 rounding_mode: RoundingMode = RoundingMode.ROUND):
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
        
        if self.R2 > 1:
            self.has_equalization = True
            taps = 31 if self.R2 <= 8 else 63
            self.eq_coeffs = self._design_lowpass(taps, self.R2)
        else:
            self.has_equalization = False
            self.eq_coeffs = np.array([1.0])

        self.eq_coeffs_q = self.eq_format.quantize(self.eq_coeffs)

        # EQ filter state
        self.eq_delay_line = np.zeros(len(self.eq_coeffs_q))

    def _design_lowpass(self, taps: int, decimation: int) -> np.ndarray:
        n = np.arange(taps) - (taps - 1) / 2
        cutoff = 0.5 / decimation * 0.9
        h = np.sinc(2 * cutoff * n)
        window = np.blackman(taps)
        h *= window
        h /= np.sum(h)
        return h.astype(np.float64)

    def reset(self):
        self.cic_filter.reset()
        self.eq_delay_line = np.zeros(len(self.eq_coeffs_q))
        self.input_format.reset_overflow_stats()
        self.eq_format.reset_overflow_stats()
        self.output_format.reset_overflow_stats()
        
    def process(self, input_signal: np.ndarray) -> Tuple[np.ndarray, dict]:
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
                sample_q = float(self.eq_format.quantize(sample))
                self.eq_delay_line[1:] = self.eq_delay_line[:-1]
                self.eq_delay_line[0] = sample_q

                fir_sum = 0.0
                for i, coeff in enumerate(self.eq_coeffs_q):
                    prod = self.eq_format.quantize(coeff * self.eq_delay_line[i])
                    fir_sum = self.eq_format.quantize(fir_sum + prod)

                eq_output.append(float(fir_sum))

            # Final decimation by R2 (simple downsampling)
            if self.R2 > 1:
                eq_output = eq_output[::self.R2]

            # Quantize to final output format
            eq_output_array = np.asarray(eq_output, dtype=np.float64)
            final_output = self.output_format.quantize(eq_output_array)

            # Collect EQ stats
            eq_overflows, eq_underflows = self.eq_format.get_overflow_stats()
            output_overflows, output_underflows = self.output_format.get_overflow_stats()
            eq_stats = {
                "eq_overflows": eq_overflows,
                "eq_underflows": eq_underflows,
                "decimation_2_overflows": output_overflows,
                "R1": self.R1,
                "R2": self.R2,
                "eq_taps": len(self.eq_coeffs_q)
            }

        # Combined performance statistics
        combined_stats = {**cic_stats, **eq_stats}
        combined_stats["total_samples_processed"] = len(input_signal)
        combined_stats["output_samples"] = len(final_output)
        combined_stats["effective_decimation"] = len(input_signal) / len(final_output) if len(final_output) > 0 else 0
        
        return final_output, combined_stats
