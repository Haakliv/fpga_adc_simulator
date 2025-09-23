import numpy as np
from typing import Dict
from .core import (DeltaSigmaModulator, DecimationFilter, FPGAResourceEstimator)

class SimulationConfig:
    def __init__(self, fs: float = 64e6, fin: float = 1e6, amplitude: float = 0.5, 
                 osr: int = 64, order: int = 1, n_samples: int = 2**14, 
                 quantizer_bits: int = 1, enable_noise: bool = True, 
                 fpga_family: str = "Agilex 5", enable_fixed_point: bool = False, 
                 rng_seed: int = 42):
        # Basic simulation parameters
        self.fs = fs
        self.fin = fin  
        self.amplitude = amplitude
        self.osr = osr
        self.order = order
        self.n_samples = n_samples
        self.quantizer_bits = quantizer_bits
        self.enable_noise = enable_noise
        self.fpga_family = fpga_family
        self.enable_fixed_point = enable_fixed_point
        self.rng_seed = rng_seed
        
        # Fixed-point configuration (simplified)
        self.word_length = 16  # Legacy parameter
        self.integrator_word_length = 32  # Used for FPGA resource estimation

class SousaFirstOrderRC(DeltaSigmaModulator):
    def __init__(self, config: SimulationConfig, rc_time_constant: float = None,
                 hysteresis: float = 0.0, excess_loop_delay: float = 0.0,
                 dac_type: str = "NRZ", dither_amplitude: float = 0.0,
                 auto_stabilize: bool = False, loop_gain_reduction: float = 1.0):
        self.config = config
        
        self.dt = 1.0 / config.fs
        
        # Add missing attributes needed by process_sample
        self.loop_gain_mode = "CT"  # Continuous-time mode
        self.loop_gain_reduction = loop_gain_reduction
        self.enable_component_variations = False
        self.enable_thermal_noise = True
        
        # Calculate RC time constant 
        if rc_time_constant is not None:
            self.rc_tau = rc_time_constant
        else:
            # Default to 100*T_s for reasonable integration
            self.rc_tau = 100.0 * self.dt
        
        # Base parameters
        self.hysteresis = hysteresis
        self.excess_loop_delay = excess_loop_delay
        self.dac_type = dac_type
        self.dither_amplitude = dither_amplitude
        self.auto_stabilize = auto_stabilize

        # Simplified comparator modeling
        self.effective_hysteresis = self.hysteresis
        self.decision_time = 0.0
        self.metastable_time_constant = 0.0

        # Calculate thermal noise if enabled
        if self.enable_thermal_noise:
            # 4kTR thermal noise for RC integrator
            k_b = 1.38064852e-23  # Boltzmann constant
            T = 300  # Room temperature in Kelvin
            R = 1000  # Typical resistance (1k ohm)
            self.thermal_noise_rms = np.sqrt(4 * k_b * T * R * (self.config.fs / 2))
        else:
            self.thermal_noise_rms = 0.0
        
        # Default comparator characteristics
        self.comparator_offset = 0.0  # No DC offset
        self.comparator_hysteresis_spread = 0.0  # No hysteresis
        self.comparator_noise_rms = 0.0  # No comparator noise
        self.decision_time_ratio = 0.0  # No decision time modeling
        self.enable_metastability = False  # No metastability
        self.metastable_threshold = 0.001  # Default threshold
        self.metastable_probability = 0.0  # No metastability

        # Stability and DAC management for excess delay
        self.delay_buffer_size = max(2, int(np.ceil(self.excess_loop_delay)) + 1)
        
        # Initialize parent class after setting up all attributes
        super().__init__(order=1, osr=config.osr, enable_nonlinearity=True)

        # States
        self.vc = 0.0              # integrator (capacitor) state
        self.prev_output = 0.0     # y[n-1]
        self.delayed_feedback = 0.0 # z^{-delay} feedback buffer
        self.dac_phase = 0
        
        # Comparator state for realistic modeling
        self.comparator_state = 0.0      # Previous comparator output
        self.decision_pending = False    # Decision in progress
        self.decision_start_time = 0.0   # When current decision started
        self.metastable_state = False    # Currently in metastable state

        # Create decimation filter (always floating-point since fixed-point is never used)
        self.decimation_filter = DecimationFilter(config.osr, "two_stage")
        self.fixed_point_enabled = False

    def reset(self):
        super().reset()
        self.vc = 0.0
        self.prev_output = 0.0
        self.delayed_feedback = 0.0
        self.dac_phase = 0
        self.delay_buffer = [0.0] * self.delay_buffer_size
        self.rng = np.random.RandomState(self.config.rng_seed)
        
        # Reset comparator state
        self.comparator_state = 0.0
        self.decision_pending = False
        self.decision_start_time = 0.0
        self.metastable_state = False

    def theoretical_enob(self, osr: int = None) -> float:
        if osr is None:
            osr = self.config.osr
        
        # First-order ΣΔ theoretical ENOB
        theoretical_enob = 1.5 * np.log2(osr) - 0.5
        
        # Apply realistic degradations for continuous-time implementation
        # - Excess loop delay reduces performance
        # - RC integrator non-idealities
        # - Comparator offset and noise
        
        degradation_db = 0.0
        
        # Excess loop delay degradation (empirical)
        if hasattr(self, 'excess_loop_delay') and self.excess_loop_delay > 0:
            degradation_db += min(6.0, 3.0 * self.excess_loop_delay)  # ~3dB per cycle of delay
        
        # RC integrator non-idealities
        if hasattr(self, 'enable_component_variations') and self.enable_component_variations:
            degradation_db += 1.0  # Component tolerances
        
        # Thermal noise degradation
        if hasattr(self, 'enable_thermal_noise') and self.enable_thermal_noise:
            degradation_db += 0.5  # Resistor thermal noise
        
        # Comparator non-idealities
        if hasattr(self, 'comparator_offset') and abs(self.comparator_offset) > 0.001:  # >1mV
            degradation_db += 1.0  # Offset effects
        
        if hasattr(self, 'comparator_hysteresis') and self.comparator_hysteresis > 0.001:  # >1mV
            degradation_db += 0.5  # Hysteresis effects
        
        # Convert degradation to ENOB loss
        enob_loss = degradation_db / 6.02  # 6.02 dB per bit
        
        return theoretical_enob - enob_loss

    def theoretical_sndr_db(self, osr: int = None) -> float:
        enob = self.theoretical_enob(osr)
        # SNDR ≈ 6.02*ENOB + 1.76 dB
        return 6.02 * enob + 1.76

    def process_sample(self, x: float) -> float:
        a = np.exp(-self.dt / self.rc_tau)

        # Implement excess loop delay in feedback path
        if self.excess_loop_delay == 0.0:
            # No delay - use previous output directly
            delayed_feedback = self.prev_output
        else:
            # Add current output to delay buffer
            self.delay_buffer.append(self.prev_output)
            
            # Implement fractional delay via linear interpolation
            delay_samples = self.excess_loop_delay
            delay_int = int(np.floor(delay_samples))
            delay_frac = delay_samples - delay_int
            
            if delay_int >= len(self.delay_buffer):
                # Not enough history - use oldest available
                delayed_feedback = self.delay_buffer[0] if self.delay_buffer else 0.0
            elif delay_frac == 0.0:
                # Integer delay - direct lookup
                delayed_feedback = self.delay_buffer[-(delay_int + 1)]
            else:
                # Fractional delay - linear interpolation
                if delay_int + 1 < len(self.delay_buffer):
                    y1 = self.delay_buffer[-(delay_int + 1)]
                    y2 = self.delay_buffer[-(delay_int + 2)]
                    delayed_feedback = (1 - delay_frac) * y1 + delay_frac * y2
                else:
                    delayed_feedback = self.delay_buffer[-(delay_int + 1)]
            
            # Maintain buffer size
            if len(self.delay_buffer) > self.delay_buffer_size:
                self.delay_buffer = self.delay_buffer[-self.delay_buffer_size:]

        # DAC pulse shaping while preserving average loop gain
        duty = 1.0
        pulse_on = True
        if self.dac_type == "RZ":
            self.dac_phase = (self.dac_phase + 1) % 2
            duty = 0.5
            pulse_on = (self.dac_phase == 0)
        elif self.dac_type == "HRZ":
            self.dac_phase = (self.dac_phase + 1) % 4
            duty = 0.25
            pulse_on = (self.dac_phase == 0)

        if self.dac_type in ("RZ", "HRZ"):
            feedback = (delayed_feedback / duty) if pulse_on else 0.0
        else:
            feedback = delayed_feedback  # NRZ default

        # ---- Switchable integrator implementation with delay compensation ----
        # CT mode (physically realistic): alpha = (1-a) for true RC behavior
        # DT mode (prototype): alpha = 1.0 for discrete-time prototype
        if self.loop_gain_mode == "CT":
            alpha = (1.0 - a) * self.loop_gain_reduction  # Apply delay compensation
        elif self.loop_gain_mode == "DT":
            alpha = 1.0 * self.loop_gain_reduction         # Apply delay compensation
        else:
            raise ValueError(f"Invalid loop_gain_mode: {self.loop_gain_mode}. Use 'CT' or 'DT'.")
        
        # RC integrator with thermal noise
        integrator_input = x - feedback
        
        # Add resistor thermal noise to the integrator input
        if self.enable_thermal_noise and self.config.enable_noise:
            thermal_noise = self.rng.normal(0, self.thermal_noise_rms)
            integrator_input += thermal_noise
        
        # Update integrator state with fixed-point or floating-point arithmetic
        if self.fixed_point_enabled:
            # Fixed-point integrator calculation
            vc_update = a * self.vc + alpha * integrator_input
            self.vc = self.integrator_format.quantize(vc_update)
        else:
            # Floating-point integrator calculation  
            self.vc = a * self.vc + alpha * integrator_input

        # Realistic comparator with offset, hysteresis, noise, and finite decision time
        s = self.vc + (self.rng.uniform(-self.dither_amplitude, self.dither_amplitude)
                       if self.dither_amplitude > 0 else 0.0)

        # Add comparator offset and input-referred noise
        s_with_offset = s + self.comparator_offset
        if self.config.enable_noise:
            comparator_noise = self.rng.normal(0, self.comparator_noise_rms)
            s_with_offset += comparator_noise

        # Realistic comparator decision with hysteresis and metastability
        output = self._realistic_comparator_decision(s_with_offset)

        self.prev_output = output
        return output

    def _realistic_comparator_decision(self, input_voltage: float) -> float:
        # Determine hysteresis thresholds based on previous state
        if self.comparator_state > 0:
            # Previous output was +1, need to go below -hysteresis to switch to -1
            threshold_high = self.effective_hysteresis / 2
            threshold_low = -self.effective_hysteresis / 2
        else:
            # Previous output was -1, need to go above +hysteresis to switch to +1  
            threshold_high = self.effective_hysteresis / 2
            threshold_low = -self.effective_hysteresis / 2
        
        # Check for clear decision outside hysteresis band
        if input_voltage > threshold_high:
            ideal_output = 1.0
        elif input_voltage < threshold_low:
            ideal_output = -1.0
        else:
            # In hysteresis band - check for metastability if enabled
            if self.enable_metastability and abs(input_voltage) < self.metastable_threshold:
                # Very close to threshold - potential metastability
                metastable_prob = self.metastable_probability * np.exp(-abs(input_voltage) / self.metastable_threshold)
                
                if self.rng.random() < metastable_prob:
                    # Enter metastable state - model as delayed decision with possible bit error
                    if self.rng.random() < 0.1:  # 10% chance of wrong decision during metastability
                        ideal_output = -self.comparator_state  # Wrong decision
                    else:
                        ideal_output = self.comparator_state   # Hold previous state longer
                else:
                    ideal_output = self.comparator_state  # Stay in hysteresis band
            else:
                ideal_output = self.comparator_state  # Stay in hysteresis band
        
        # Model finite decision time by delaying output changes
        # For simplicity, implement as probability of delayed switching
        if ideal_output != self.comparator_state and self.decision_time_ratio > 0:
            # Decision change required - model finite decision time
            decision_delay_prob = self.decision_time_ratio
            
            if self.rng.random() < decision_delay_prob:
                # Decision delayed - keep previous output
                output = self.comparator_state
            else:
                # Decision made in time
                output = ideal_output
                self.comparator_state = output
        else:
            # No change or no decision time modeling
            output = ideal_output
            self.comparator_state = output
        
        return output

    def process(self, input_signal: np.ndarray) -> np.ndarray:
        # Run delta-sigma modulation
        modulated = np.zeros(len(input_signal))
        for i, sample in enumerate(input_signal):
            modulated[i] = self.process_sample(sample)
        
        # Decimation filtering with fixed-point or floating-point
        if self.fixed_point_enabled:
            # Fixed-point decimation with performance statistics
            output, stats = self.decimation_filter.process(modulated)
            self.fixed_point_stats = stats
            return output
        else:
            # Floating-point decimation
            return self.decimation_filter.process(modulated)

    def get_fpga_resources(self) -> Dict[str, object]:
        base = FPGAResourceEstimator.estimate_resources(1, self.config.osr, self.config.enable_fixed_point)

        if self.config.enable_fixed_point:
            # Fixed-point implementation requires specific resources
            extra_logic = 75   # Fixed-point RC math, saturation, rounding
            extra_dsp = 0      # Fixed-point uses logic instead of DSP blocks
            extra_memory = 24  # Larger word lengths require more memory
            
            # Add CIC-specific resources
            cic_logic = 150 * (3)  # 3 integrator stages
            cic_memory = self.config.integrator_word_length * 4  # State storage
        else:
            # Floating-point implementation
            extra_logic = 50   # Basic RC math & control
            extra_dsp = 1      # Floating-point multiplication
            extra_memory = 16  # Standard memory usage
            
            cic_logic = 0
            cic_memory = 0

        if self.dac_type in ["RZ", "HRZ"]:
            extra_logic += 20
        if self.dither_amplitude > 0:
            extra_logic += 30
            extra_dsp += 1

        rc_details = {
            "tau_over_ts_ratio": self.rc_tau / self.dt,
            "thermal_noise_rms_uv": getattr(self, "thermal_noise_rms", 0.0) * 1e6,
            "thermal_noise_enabled": self.enable_thermal_noise,
        }

        comparator_details = {
            "threshold_offset_mv": self.comparator_offset * 1000,
            "hysteresis_spread_mv": self.comparator_hysteresis_spread * 1000,
            "effective_hysteresis_mv": self.effective_hysteresis * 1000,
            "decision_time_ratio": self.decision_time_ratio,
            "metastability_enabled": self.enable_metastability,
            "noise_rms_mv": getattr(self, "comparator_noise_rms", 0.0) * 1000,
        }

        return {
            "logic_elements": base["logic_elements"] + extra_logic + cic_logic,
            "dsp_blocks": base["dsp_blocks"] + extra_dsp,
            "memory_bits": base["memory_bits"] + extra_memory + cic_memory,
            "external_components": 2,
            "enhancements": {
                "dac_type": self.dac_type,
                "dither_enabled": self.dither_amplitude > 0,
                "excess_loop_delay_cycles": self.excess_loop_delay,
                "auto_stabilize": self.auto_stabilize,
                "loop_gain_reduction": self.loop_gain_reduction,
                "hysteresis": self.hysteresis,
                "loop_gain_mode": self.loop_gain_mode,
                "fixed_point_enabled": self.config.enable_fixed_point
            },
            "realistic_rc_integrator": rc_details,
            "realistic_comparator": comparator_details,
        }

    def get_fixed_point_performance(self) -> Dict:
        if not self.fixed_point_enabled or not hasattr(self, "integrator_format"):
            return {"fixed_point_enabled": False}
        
        # Get integrator overflow statistics
        integrator_overflows, integrator_underflows = self.integrator_format.get_overflow_stats()
        
        # Combine with decimation filter statistics
        stats = {
            "fixed_point_enabled": True,
            "integrator_overflows": integrator_overflows,
            "integrator_underflows": integrator_underflows,
            "integrator_word_length": self.integrator_format.word_length,
            "integrator_fractional_bits": self.integrator_format.fractional_bits,
            "integrator_range": [self.integrator_format.min_value, self.integrator_format.max_value],
            "integrator_resolution": self.integrator_format.resolution
        }
        
        # Add decimation filter statistics if available
        if hasattr(self, 'fixed_point_stats') and self.fixed_point_stats:
            stats.update(self.fixed_point_stats)
        
        return stats

    def get_architecture_metrics(self, test_signal: np.ndarray, 
                                test_frequency: float):
        # Simple object with just the external_components attribute that main.py uses
        class SimpleMetrics:
            def __init__(self):
                self.external_components = 2  # R + C for RC integrator
        return SimpleMetrics()

class TDCDeltaSigma(DeltaSigmaModulator):
    def __init__(self, config: SimulationConfig,
                 tdc_lsb: float = 10e-12,           # TDC resolution (seconds)
                 jitter_rms: float = 2e-12):        # RMS jitter (seconds)
        self.config = config

        self.dt = 1.0 / config.fs

        # Basic TDC parameters - only what's actually used
        self.tdc_lsb = tdc_lsb
        self.jitter_rms = jitter_rms

        # Create per-instance RNG for repeatability
        self.rng = np.random.RandomState(config.rng_seed)

        # Noise statistics kept in the time domain for consistency
        self.sigma_quantization = tdc_lsb / np.sqrt(12)
        self.sigma_jitter = jitter_rms
        self.sigma_dnl = 0.1 * tdc_lsb
        self.sigma_phase_noise = 0.05 * tdc_lsb
        self.sigma_v2t = 0.02 * tdc_lsb
        self.sigma_total = np.hypot(self.sigma_quantization, self.sigma_jitter)
        self.temp_coeff = 50e-6  # Relative drift per Kelvin

        # Default attributes needed by reset()
        self.delay_buffer_size = 2
        self.temperature_drift = 0.0
        self.comparator_state = 0.0
        self.decision_pending = False
        self.decision_start_time = 0.0
        self.metastable_state = False

        # Additional attributes needed by process_sample
        self.excess_loop_delay = 0.5  # Default excess delay
        self.loop_gain_reduction = 1.0
        self.auto_stabilize = False
        self.enable_component_variations = False
        self.enable_thermal_noise = False  # TDC doesn't use thermal noise

        # TDC-specific attributes
        self.v2t_method = "lvds_rc"  # Default voltage-to-time conversion
        self.v2t_gain = 1000.0  # Default V→T gain (ps/mV)
        self.voltage_to_time = self.v2t_gain * 1e-9  # Seconds per volt (small-signal)
        self.v2t_nonlinearity = 0.01  # 1% nonlinearity
        self.external_components = 0  # No external components by default
        self.enable_metastability = False
        self.metastable_threshold = 0.001
        self.metastable_probability = 0.0
        self.comparator_offset = 0.0
        self.comparator_hysteresis_spread = 0.0
        self.comparator_noise_rms = 0.0
        self.decision_time_ratio = 0.05  # 5% of clock period
        self.metastable_time_constant = 0.0
        self.decision_time = 0.0

        # Initialize parent class
        super().__init__(order=1, osr=config.osr, enable_nonlinearity=True)

        # TDC state
        self.phase_accumulator = 0.0

        # Create decimation filter
        self.decimation_filter = DecimationFilter(config.osr, "two_stage")
    
    def reset(self):
        super().reset()
        self.phase_accumulator = 0.0
        self.temperature_drift = 0.0
        self.delay_buffer = [0.0] * self.delay_buffer_size
        
        # Reset comparator state
        self.comparator_state = 0.0
        self.decision_pending = False
        self.decision_start_time = 0.0
        self.metastable_state = False
    
    def process_sample(self, x: float) -> float:
        # Implement excess loop delay in feedback path
        if self.excess_loop_delay == 0.0:
            # No delay - use previous output from history
            feedback = self.output_history[-1] if self.output_history else 0.0
        else:
            # Add current output to delay buffer first (if we have history)
            if self.output_history:
                self.delay_buffer.append(self.output_history[-1])
            
            # Implement fractional delay via linear interpolation
            delay_samples = self.excess_loop_delay
            delay_int = int(np.floor(delay_samples))
            delay_frac = delay_samples - delay_int
            
            if delay_int >= len(self.delay_buffer):
                # Not enough history - use zero feedback
                feedback = 0.0
            elif delay_frac == 0.0:
                # Integer delay - direct lookup
                feedback = self.delay_buffer[-(delay_int + 1)]
            else:
                # Fractional delay - linear interpolation
                if delay_int + 1 < len(self.delay_buffer):
                    y1 = self.delay_buffer[-(delay_int + 1)]
                    y2 = self.delay_buffer[-(delay_int + 2)]
                    feedback = (1 - delay_frac) * y1 + delay_frac * y2
                else:
                    feedback = self.delay_buffer[-(delay_int + 1)]
            
            # Maintain buffer size
            if len(self.delay_buffer) > self.delay_buffer_size:
                self.delay_buffer = self.delay_buffer[-self.delay_buffer_size:]
        
        # Proper delta-sigma integrator with loop gain compensation
        error = x - feedback
        self.state = self.state + (error * self.loop_gain_reduction)
        
        # Voltage-to-time conversion with method-specific characteristics
        voltage_input = self.state
        voltage_mv = voltage_input * 1e3

        if self.v2t_method == "slope_ramp":
            # Prevent division by zero by biasing the transfer
            v_offset_mv = 100.0
            base_delay_ps = self.v2t_gain / (abs(voltage_mv) + v_offset_mv)
            if voltage_input < 0:
                base_delay_ps *= -1
        else:
            base_delay_ps = self.v2t_gain * voltage_mv

        if abs(voltage_input) > 0.1:
            base_delay_ps *= 1 + self.v2t_nonlinearity * (voltage_input ** 2)

        base_time_s = base_delay_ps * 1e-12

        # Map comparator offset/noise into the time domain
        base_time_s += self.comparator_offset * self.voltage_to_time
        if self.config.enable_noise and self.comparator_noise_rms > 0.0:
            comparator_noise = self.rng.normal(0, self.comparator_noise_rms)
            base_time_s += comparator_noise * self.voltage_to_time

        if self.enable_nonlinearity:
            quantization_noise = self.rng.normal(0, self.sigma_quantization)
            jitter_noise = self.rng.normal(0, self.sigma_jitter)
            tdc_code = int(abs(base_time_s) / self.tdc_lsb) % 256  # 8-bit TDC
            dnl_error = self.rng.normal(0, self.sigma_dnl) * (1 + 0.1 * np.sin(2 * np.pi * tdc_code / 256))
            phase_noise = self.rng.normal(0, self.sigma_phase_noise)
            v2t_noise = self.rng.normal(0, self.sigma_v2t)
            temp_variation = self.rng.normal(0, 0.1)
            self.temperature_drift += temp_variation * self.temp_coeff * self.tdc_lsb

            total_time = (base_time_s + quantization_noise + jitter_noise +
                          dnl_error + phase_noise + v2t_noise + self.temperature_drift)

            leak_factor = 0.9999
            self.state *= leak_factor
        else:
            total_time = base_time_s

        output = self._realistic_tdc_comparator_decision(total_time)
        
        self.output_history.append(output)
        if len(self.output_history) > 10:
            self.output_history = self.output_history[-10:]
        
        return output
    
    def _realistic_tdc_comparator_decision(self, input_time: float) -> float:
        # Determine hysteresis thresholds based on previous state and method
        hysteresis_level = self.comparator_hysteresis_spread * self.voltage_to_time

        if self.comparator_state > 0:
            # Previous output was +1, need to go below -hysteresis to switch to -1
            threshold_high = hysteresis_level / 2
            threshold_low = -hysteresis_level / 2
        else:
            # Previous output was -1, need to go above +hysteresis to switch to +1  
            threshold_high = hysteresis_level / 2
            threshold_low = -hysteresis_level / 2
        
        # Check for clear decision outside hysteresis band
        if input_time > threshold_high:
            ideal_output = 1.0
        elif input_time < threshold_low:
            ideal_output = -1.0
        else:
            # In hysteresis band - check for metastability if enabled
            metastable_threshold_time = self.metastable_threshold * self.voltage_to_time
            if self.enable_metastability and abs(input_time) < metastable_threshold_time:
                # Very close to threshold - potential metastability (critical for TDC precision)
                normalized_input = metastable_threshold_time if metastable_threshold_time > 0 else 1.0
                metastable_prob = self.metastable_probability * np.exp(-abs(input_time) / normalized_input)

                if self.rng.random() < metastable_prob:
                    # Enter metastable state - more critical for TDC timing precision
                    # For TDC, metastability often causes timing errors
                    if self.rng.random() < 0.15:  # 15% chance of timing error during metastability
                        ideal_output = -self.comparator_state  # Wrong decision
                    else:
                        ideal_output = self.comparator_state   # Hold previous state longer
                else:
                    ideal_output = self.comparator_state  # Stay in hysteresis band
            else:
                ideal_output = self.comparator_state  # Stay in hysteresis band
        
        # Model finite decision time (more critical for TDC due to timing precision)
        if ideal_output != self.comparator_state and self.decision_time_ratio > 0:
            # Decision change required - model finite decision time
            decision_delay_prob = self.decision_time_ratio
            
            # TDC timing requires faster decisions - higher penalty for delay
            if self.rng.random() < decision_delay_prob:
                # Decision delayed - keep previous output (timing error)
                output = self.comparator_state
            else:
                # Decision made in time
                output = ideal_output
                self.comparator_state = output
        else:
            # No change or no decision time modeling
            output = ideal_output
            self.comparator_state = output
        
        return output
    
    def process(self, input_signal: np.ndarray) -> np.ndarray:
        modulated = np.zeros(len(input_signal))
        for i, sample in enumerate(input_signal):
            modulated[i] = self.process_sample(sample)
        
        return self.decimation_filter.process(modulated)
    
    def get_fpga_resources(self) -> Dict[str, object]:
        base = FPGAResourceEstimator.estimate_resources(1, self.config.osr, self.config.enable_fixed_point)
        
        # TDC requires additional resources for:
        # - Delay line/carry chain (100-200 LEs depending on resolution)
        # - Phase accumulator and timing logic
        # - Noise shaping logic
        # - Calibration and DNL correction
        # - V→T conversion interface logic
        
        # Calculate TDC overhead based on resolution
        resolution_ps = self.tdc_lsb * 1e12
        if resolution_ps <= 5:
            tdc_overhead = 300  # Very fine resolution
        elif resolution_ps <= 10:
            tdc_overhead = 200  # Fine resolution
        elif resolution_ps <= 20:
            tdc_overhead = 150  # Medium resolution
        else:
            tdc_overhead = 100  # Coarse resolution
        
        # Add V→T conversion overhead
        v2t_overhead = 0
        if self.v2t_method == "lvds_rc":
            v2t_overhead = 30   # LVDS driver + timing logic
        elif self.v2t_method == "vco":
            v2t_overhead = 50   # VCO control + frequency measurement
        elif self.v2t_method == "slope_ramp":
            v2t_overhead = 40   # Slope generator + threshold detection
        elif self.v2t_method == "threshold_delay":
            v2t_overhead = 80   # Multi-threshold buffer chain + calibration
        
        return {
            "logic_elements": base["logic_elements"] + tdc_overhead + v2t_overhead,
            "dsp_blocks": base["dsp_blocks"],
            "memory_bits": base["memory_bits"] + 512,  # Calibration LUT
            "external_components": self.external_components,
            "v2t_method": self.v2t_method,
            "tdc_resolution_ps": resolution_ps,
            "estimated_jitter_rms_ps": self.jitter_rms * 1e12,
            "total_noise_equivalent_seconds": self.sigma_total,
            "v2t_gain_ps_per_mv": self.v2t_gain,
            "v2t_nonlinearity_percent": self.v2t_nonlinearity * 100,
            "excess_loop_delay_cycles": self.excess_loop_delay,
            "loop_gain_reduction": self.loop_gain_reduction,
            "auto_stabilize": self.auto_stabilize,
            "realistic_v2t_comparator": {
                "threshold_offset_mv": self.comparator_offset * 1000,
                "hysteresis_spread_mv": self.comparator_hysteresis_spread * 1000,
                "decision_time_ratio": self.decision_time_ratio,
                "metastability_enabled": self.enable_metastability,
                "noise_rms_mv": self.comparator_noise_rms * 1000,
                "metastable_threshold_mv": self.metastable_threshold * 1000,
                "metastable_probability": self.metastable_probability
            }
        }

    def get_architecture_metrics(self, test_signal: np.ndarray, 
                                test_frequency: float):
        # Simple object with just the external_components attribute that main.py uses
        class SimpleMetrics:
            def __init__(self):
                self.external_components = 0  # TDC typically has no external components
        return SimpleMetrics()

class HybridTDCDeltaSigma(DeltaSigmaModulator):
    def __init__(self, config: SimulationConfig,
                 tdc_lsb: float = 8e-12,           # TDC resolution (8ps typical)
                 jitter_rms: float = 1.5e-12):      # RMS jitter (1.5ps)
        self.config = config

        self.dt = 1.0 / config.fs

        # Basic TDC parameters - only what's actually used
        self.tdc_lsb = tdc_lsb
        self.jitter_rms = jitter_rms

        # Create per-instance RNG for repeatability
        self.rng = np.random.RandomState(config.rng_seed)

        # Noise statistics in time domain
        self.sigma_quantization = tdc_lsb / np.sqrt(12)
        self.sigma_jitter = jitter_rms
        self.sigma_dnl = 0.1 * tdc_lsb
        self.sigma_phase_noise = 0.05 * tdc_lsb
        self.sigma_v2t = 0.02 * tdc_lsb
        self.sigma_total = np.hypot(self.sigma_quantization, self.sigma_jitter)
        self.temp_coeff = 50e-6

        # Default attributes needed by reset() and other methods
        self.delay_buffer_size = 2
        self.comparator_state = 0.0
        self.decision_pending = False
        self.decision_start_time = 0.0
        self.metastable_state = False
        self.temperature_drift = 0.0

        # Additional attributes needed by process_sample
        self.excess_loop_delay = 0.5
        self.loop_gain_reduction = 1.0
        self.auto_stabilize = False
        self.enable_component_variations = False
        self.enable_thermal_noise = False

        # Hybrid-specific attributes
        self.v2t_method = "threshold_comp"
        self.v2t_gain = 1000.0
        self.voltage_to_time = self.v2t_gain * 1e-9
        self.v2t_nonlinearity = 0.01
        self.external_components = 0
        self.enable_metastability = False
        self.metastable_threshold = 0.001
        self.metastable_probability = 0.0
        self.comparator_offset = 0.0
        self.comparator_hysteresis_spread = 0.0
        self.comparator_noise_rms = 0.0
        self.decision_time_ratio = 0.05
        self.metastable_time_constant = 0.0
        self.decision_time = 0.0

        # Initialize delay buffer and parent class
        self.delay_buffer = [0.0] * self.delay_buffer_size

        # Initialize parent class
        super().__init__(order=1, osr=config.osr, enable_nonlinearity=True)

        # Create decimation filter
        self.decimation_filter = DecimationFilter(config.osr, "two_stage")

    def reset(self):
        super().reset()
        self.delay_buffer = [0.0] * self.delay_buffer_size
        self.temperature_drift = 0.0
        self.comparator_state = 0.0
        self.decision_pending = False
        self.decision_start_time = 0.0
        self.metastable_state = False

    def process_sample(self, x: float) -> float:
        # Implement excess loop delay in feedback path
        if self.excess_loop_delay == 0.0:
            # No delay - use previous output from history
            feedback = self.output_history[-1] if self.output_history else 0.0
        else:
            # Add current output to delay buffer first (if we have history)
            if self.output_history:
                self.delay_buffer.append(self.output_history[-1])
            
            # Implement fractional delay via linear interpolation
            delay_samples = self.excess_loop_delay
            delay_int = int(np.floor(delay_samples))
            delay_frac = delay_samples - delay_int
            
            if delay_int >= len(self.delay_buffer):
                # Not enough history - use zero feedback
                feedback = 0.0
            elif delay_frac == 0.0:
                # Integer delay - direct lookup
                feedback = self.delay_buffer[-(delay_int + 1)]
            else:
                # Fractional delay - linear interpolation
                if delay_int + 1 < len(self.delay_buffer):
                    y1 = self.delay_buffer[-(delay_int + 1)]
                    y2 = self.delay_buffer[-(delay_int + 2)]
                    feedback = (1 - delay_frac) * y1 + delay_frac * y2
                else:
                    feedback = self.delay_buffer[-(delay_int + 1)]
            
            # Maintain buffer size
            if len(self.delay_buffer) > self.delay_buffer_size:
                self.delay_buffer = self.delay_buffer[-self.delay_buffer_size:]

        # Integrator with loop gain compensation
        error = x - feedback
        self.state += error * self.loop_gain_reduction
        
        # TDC quantizer with V→T conversion
        voltage_input = self.state
        voltage_mv = voltage_input * 1e3

        if self.v2t_method == "time_amp":
            base_delay_ps = self.v2t_gain * voltage_mv
        else:
            clipped_mv = np.clip(voltage_mv, -2000.0, 2000.0)
            base_delay_ps = self.v2t_gain * clipped_mv

        if abs(voltage_input) > 0.1:
            base_delay_ps *= 1 + self.v2t_nonlinearity * (voltage_input ** 2)

        base_time_s = base_delay_ps * 1e-12

        base_time_s += self.comparator_offset * self.voltage_to_time
        if self.config.enable_noise and self.comparator_noise_rms > 0.0:
            quantizer_noise = self.rng.normal(0, self.comparator_noise_rms)
            base_time_s += quantizer_noise * self.voltage_to_time

        if self.enable_nonlinearity:
            quantization_noise = self.rng.normal(0, self.sigma_quantization)
            jitter_noise = self.rng.normal(0, self.sigma_jitter)
            tdc_code = int(abs(base_time_s) / self.tdc_lsb) % 128  # 7-bit TDC for hybrid
            dnl_error = self.rng.normal(0, self.sigma_dnl) * (1 + 0.05 * np.sin(2 * np.pi * tdc_code / 128))
            v2t_noise = self.rng.normal(0, self.sigma_v2t)
            temp_variation = self.rng.normal(0, 0.1)
            self.temperature_drift += temp_variation * self.temp_coeff * self.tdc_lsb

            total_time = (base_time_s + quantization_noise + jitter_noise +
                          dnl_error + v2t_noise + self.temperature_drift)
        else:
            total_time = base_time_s

        # Realistic TDC quantizer with comparator characteristics
        output = self._realistic_hybrid_tdc_decision(total_time)
        
        self.output_history.append(output)
        if len(self.output_history) > 10:
            self.output_history = self.output_history[-10:]
        
        return output
    
    def _realistic_hybrid_tdc_decision(self, input_time: float) -> float:
        # Determine hysteresis thresholds based on previous state and method
        hysteresis_level = self.comparator_hysteresis_spread * self.voltage_to_time

        if self.comparator_state > 0:
            # Previous output was +1, need to go below -hysteresis to switch to -1
            threshold_high = hysteresis_level / 2
            threshold_low = -hysteresis_level / 2
        else:
            # Previous output was -1, need to go above +hysteresis to switch to +1  
            threshold_high = hysteresis_level / 2
            threshold_low = -hysteresis_level / 2
        
        # Check for clear decision outside hysteresis band
        if input_time > threshold_high:
            ideal_output = 1.0
        elif input_time < threshold_low:
            ideal_output = -1.0
        else:
            # In hysteresis band - check for metastability if enabled
            metastable_threshold_time = self.metastable_threshold * self.voltage_to_time
            if self.enable_metastability and abs(input_time) < metastable_threshold_time:
                # Very close to threshold - potential metastability (less critical for hybrid)
                normalized_input = metastable_threshold_time if metastable_threshold_time > 0 else 1.0
                metastable_prob = self.metastable_probability * np.exp(-abs(input_time) / normalized_input)

                if self.rng.random() < metastable_prob:
                    # Enter metastable state - less critical for hybrid due to analog integration
                    # For hybrid, metastability less likely to cause major errors
                    if self.rng.random() < 0.08:  # 8% chance of error (lower than full TDC)
                        ideal_output = -self.comparator_state  # Wrong decision
                    else:
                        ideal_output = self.comparator_state   # Hold previous state
                else:
                    ideal_output = self.comparator_state  # Stay in hysteresis band
            else:
                ideal_output = self.comparator_state  # Stay in hysteresis band
        
        # Model finite decision time (less critical for hybrid)
        if ideal_output != self.comparator_state and self.decision_time_ratio > 0:
            # Decision change required - model finite decision time
            decision_delay_prob = self.decision_time_ratio * 0.8  # 20% less critical than full TDC
            
            if self.rng.random() < decision_delay_prob:
                # Decision delayed - keep previous output
                output = self.comparator_state
            else:
                # Decision made in time
                output = ideal_output
                self.comparator_state = output
        else:
            # No change or no decision time modeling
            output = ideal_output
            self.comparator_state = output
        
        return output
    
    def process(self, input_signal: np.ndarray) -> np.ndarray:
        """Process signal and apply decimation."""
        modulated = np.zeros(len(input_signal))
        for i, sample in enumerate(input_signal):
            modulated[i] = self.process_sample(sample)
        
        return self.decimation_filter.process(modulated)
    
    def get_fpga_resources(self) -> Dict[str, object]:
        """Get FPGA resources for hybrid TDC-ΣΔ with V→T quantizer."""
        base = FPGAResourceEstimator.estimate_resources(1, self.config.osr, self.config.enable_fixed_point)
        
        # Hybrid requires fewer resources than full TDC since integration is analog
        # Only TDC quantizer needs implementation + V→T conversion
        resolution_ps = self.tdc_lsb * 1e12
        if resolution_ps <= 5:
            tdc_quantizer_overhead = 150  # Fine resolution quantizer
        elif resolution_ps <= 10:
            tdc_quantizer_overhead = 100  # Medium resolution quantizer
        else:
            tdc_quantizer_overhead = 70   # Coarse resolution quantizer
        
        # Add V→T conversion overhead for quantizer
        v2t_overhead = 0
        if self.v2t_method == "threshold_comp":
            v2t_overhead = 20   # Basic threshold logic
        elif self.v2t_method == "lvds_comp":
            v2t_overhead = 35   # LVDS driver + logic
        elif self.v2t_method == "time_amp":
            v2t_overhead = 45   # Time amplifier control + calibration
        
        return {
            "logic_elements": base["logic_elements"] + tdc_quantizer_overhead + v2t_overhead,
            "dsp_blocks": base["dsp_blocks"],
            "memory_bits": base["memory_bits"] + 256,  # Smaller calibration LUT
            "external_components": self.external_components,
            "v2t_method": self.v2t_method,
            "tdc_resolution_ps": resolution_ps,
            "estimated_jitter_rms_ps": self.jitter_rms * 1e12,
            "total_noise_equivalent_seconds": self.sigma_total,
            "v2t_gain_ps_per_mv": self.v2t_gain,
            "v2t_nonlinearity_percent": self.v2t_nonlinearity * 100,
            "excess_loop_delay_cycles": self.excess_loop_delay,
            "loop_gain_reduction": self.loop_gain_reduction,
            "auto_stabilize": self.auto_stabilize,
            "realistic_tdc_quantizer": {
                "threshold_offset_mv": self.comparator_offset * 1000,
                "hysteresis_spread_mv": self.comparator_hysteresis_spread * 1000,
                "decision_time_ratio": self.decision_time_ratio,
                "metastability_enabled": self.enable_metastability,
                "noise_rms_mv": self.comparator_noise_rms * 1000,
                "metastable_threshold_mv": self.metastable_threshold * 1000,
                "metastable_probability": self.metastable_probability
            }
        }

# Alias for compatibility
SousaZimmermanModulator = SousaFirstOrderRC
