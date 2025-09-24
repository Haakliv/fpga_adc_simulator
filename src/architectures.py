import numpy as np
from typing import Dict
from .core import DeltaSigmaModulator, DecimationFilter, FPGAResourceEstimator


class SimulationConfig:
    def __init__(
        self,
        fs: float = 64e6,
        fin: float = 1e6,
        amplitude: float = 0.5,
        osr: int = 64,
        order: int = 1,
        n_samples: int = 2 ** 14,
        enable_nonidealities: bool = True,
        fpga_family: str = "Agilex 5",
        rng_seed: int = 42,
    ):
        self.fs = fs
        self.fin = fin
        self.amplitude = amplitude
        self.osr = osr
        self.order = order
        self.n_samples = n_samples
        self.enable_nonidealities = enable_nonidealities
        self.fpga_family = fpga_family
        self.rng_seed = rng_seed


class SousaFirstOrderRC(DeltaSigmaModulator):
    def __init__(
        self,
        config: SimulationConfig,
        rc_time_constant: float = None,
        hysteresis: float = 0.0,
        excess_loop_delay: float = 0.0,
        dac_type: str = "NRZ",
        dither_amplitude: float = 0.0,
        auto_stabilize: bool = False,
        loop_gain_reduction: float = 1.0,
    ):
        self.config = config
        self.dt = 1.0 / config.fs
        self.rc_tau = rc_time_constant if rc_time_constant is not None else 100.0 * self.dt
        self.hysteresis = hysteresis
        self.excess_loop_delay = excess_loop_delay
        self.dac_type = dac_type
        self.dither_amplitude = dither_amplitude
        self.auto_stabilize = auto_stabilize
        self.loop_gain_reduction = loop_gain_reduction

        self.delay_buffer_size = max(2, int(np.ceil(self.excess_loop_delay)) + 1)
        self.effective_hysteresis = self.hysteresis
        self.comparator_offset = 0.0
        self.comparator_noise_rms = 0.0

        super().__init__(
            order=1,
            osr=config.osr,
            enable_nonidealities=config.enable_nonidealities,
            rng_seed=config.rng_seed,
        )

        self.vc = 0.0
        self.prev_output = 0.0
        self.delay_buffer = [0.0] * self.delay_buffer_size
        self.dac_phase = 0
        self.comparator_state = 0.0
        self.decimation_filter = DecimationFilter(config.osr)

    def reset(self) -> None:
        super().reset()
        self.vc = 0.0
        self.prev_output = 0.0
        self.delay_buffer = [0.0] * self.delay_buffer_size
        self.dac_phase = 0
        self.comparator_state = 0.0

    def process_sample(self, x: float) -> float:
        a = np.exp(-self.dt / self.rc_tau)

        if self.excess_loop_delay == 0.0:
            delayed_feedback = self.prev_output
        else:
            self.delay_buffer.append(self.prev_output)
            delay_samples = self.excess_loop_delay
            delay_int = int(np.floor(delay_samples))
            delay_frac = delay_samples - delay_int
            if delay_int >= len(self.delay_buffer):
                delayed_feedback = self.delay_buffer[0]
            elif delay_frac == 0.0:
                delayed_feedback = self.delay_buffer[-(delay_int + 1)]
            else:
                if delay_int + 1 < len(self.delay_buffer):
                    y1 = self.delay_buffer[-(delay_int + 1)]
                    y2 = self.delay_buffer[-(delay_int + 2)]
                    delayed_feedback = (1 - delay_frac) * y1 + delay_frac * y2
                else:
                    delayed_feedback = self.delay_buffer[-(delay_int + 1)]
            if len(self.delay_buffer) > self.delay_buffer_size:
                self.delay_buffer = self.delay_buffer[-self.delay_buffer_size:]

        duty = 1.0
        pulse_on = True
        if self.dac_type == "RZ":
            self.dac_phase = (self.dac_phase + 1) % 2
            duty = 0.5
            pulse_on = self.dac_phase == 0
        elif self.dac_type == "HRZ":
            self.dac_phase = (self.dac_phase + 1) % 4
            duty = 0.25
            pulse_on = self.dac_phase == 0

        if self.dac_type in ("RZ", "HRZ"):
            feedback = (delayed_feedback / duty) if pulse_on else 0.0
        else:
            feedback = delayed_feedback

        alpha = (1.0 - a) * self.loop_gain_reduction
        integrator_input = x - feedback
        self.vc = a * self.vc + alpha * integrator_input

        sample = self.vc
        if self.dither_amplitude > 0.0:
            sample += self.rng.uniform(-self.dither_amplitude, self.dither_amplitude)
        sample += self.comparator_offset
        if self.enable_nonidealities and self.comparator_noise_rms > 0.0:
            sample += self.rng.normal(0, self.comparator_noise_rms)

        output = self._comparator_decision(sample)
        self.prev_output = output
        self.output_history.append(output)
        if len(self.output_history) > 10:
            self.output_history = self.output_history[-10:]
        return output

    def _comparator_decision(self, value: float) -> float:
        threshold = self.effective_hysteresis / 2.0
        if value > threshold:
            self.comparator_state = 1.0
        elif value < -threshold:
            self.comparator_state = -1.0
        return self.comparator_state

    def process(self, input_signal: np.ndarray) -> np.ndarray:
        modulated = np.zeros(len(input_signal))
        for i, sample in enumerate(input_signal):
            modulated[i] = self.process_sample(sample)
        return self.decimation_filter.process(modulated)

    def get_fpga_resources(self) -> Dict[str, float]:
        resources = FPGAResourceEstimator.estimate_resources(self.config.osr, "RC")
        resources["external_components"] = 2
        return resources

    def get_architecture_metrics(self, test_signal: np.ndarray, test_frequency: float):
        class SimpleMetrics:
            def __init__(self):
                self.external_components = 2

        return SimpleMetrics()


class TDCDeltaSigma(DeltaSigmaModulator):
    def __init__(
        self,
        config: SimulationConfig,
        tdc_lsb: float = 10e-12,
        jitter_rms: float = 2e-12,
        excess_loop_delay: float = 0.0,
    ):
        self.config = config
        self.dt = 1.0 / config.fs
        self.tdc_lsb = tdc_lsb
        self.jitter_rms = jitter_rms
        self.excess_loop_delay = excess_loop_delay
        self.delay_buffer_size = max(2, int(np.ceil(self.excess_loop_delay)) + 1)
        self.sigma_quantization = tdc_lsb / np.sqrt(12)
        self.sigma_jitter = jitter_rms
        self.sigma_dnl = 0.1 * tdc_lsb
        self.temperature_drift = 0.0

        super().__init__(
            order=1,
            osr=config.osr,
            enable_nonidealities=config.enable_nonidealities,
            rng_seed=config.rng_seed,
        )

        self.decimation_filter = DecimationFilter(config.osr)
        self.delay_buffer = [0.0] * self.delay_buffer_size

    def reset(self) -> None:
        super().reset()
        self.temperature_drift = 0.0
        self.delay_buffer = [0.0] * self.delay_buffer_size

    def process_sample(self, x: float) -> float:
        if self.excess_loop_delay == 0.0:
            feedback = self.output_history[-1] if self.output_history else 0.0
        else:
            if self.output_history:
                self.delay_buffer.append(self.output_history[-1])
                if len(self.delay_buffer) > self.delay_buffer_size:
                    self.delay_buffer = self.delay_buffer[-self.delay_buffer_size:]
            delay_samples = self.excess_loop_delay
            delay_int = int(np.floor(delay_samples))
            delay_frac = delay_samples - delay_int
            if delay_int >= len(self.delay_buffer):
                feedback = 0.0
            elif delay_frac == 0.0:
                feedback = self.delay_buffer[-(delay_int + 1)]
            else:
                if delay_int + 1 < len(self.delay_buffer):
                    y1 = self.delay_buffer[-(delay_int + 1)]
                    y2 = self.delay_buffer[-(delay_int + 2)]
                    feedback = (1 - delay_frac) * y1 + delay_frac * y2
                else:
                    feedback = self.delay_buffer[-(delay_int + 1)]

        error = x - feedback
        self.state += error

        time_error = self.state * self.tdc_lsb
        if self.enable_nonidealities:
            quantization_noise = self.rng.normal(0, self.sigma_quantization)
            jitter_noise = self.rng.normal(0, self.sigma_jitter)
            dnl_error = self.rng.normal(0, self.sigma_dnl)
            self.temperature_drift += self.rng.normal(0, 0.05) * self.tdc_lsb
            total_time = time_error + quantization_noise + jitter_noise + dnl_error + self.temperature_drift
            self.state *= 0.9999
        else:
            total_time = time_error

        output = 1.0 if total_time >= 0 else -1.0
        self.output_history.append(output)
        if len(self.output_history) > 10:
            self.output_history = self.output_history[-10:]
        return output

    def process(self, input_signal: np.ndarray) -> np.ndarray:
        modulated = np.zeros(len(input_signal))
        for i, sample in enumerate(input_signal):
            modulated[i] = self.process_sample(sample)
        return self.decimation_filter.process(modulated)

    def get_fpga_resources(self) -> Dict[str, float]:
        resources = FPGAResourceEstimator.estimate_resources(self.config.osr, "TDC")
        resources["external_components"] = 0
        return resources

    def get_architecture_metrics(self, test_signal: np.ndarray, test_frequency: float):
        class SimpleMetrics:
            def __init__(self):
                self.external_components = 0

        return SimpleMetrics()


SousaZimmermanModulator = SousaFirstOrderRC
