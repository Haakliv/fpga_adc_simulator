import numpy as np
from scipy import signal
from typing import Tuple, Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from .architectures import SimulationConfig


def create_coherent_test_signal(
    fs: float,
    n_out: int,
    osr: int,
    k: int = 7,
    amplitude: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Create a coherent sinusoidal stimulus for a decimated sequence."""

    n_out = int(n_out)
    osr = int(osr)
    if n_out < 2 or osr < 1:
        raise ValueError("n_out must be >= 2 and osr must be >= 1 for coherent tone generation")

    max_bin = max(1, n_out // 2 - 1)
    k = max(1, min(int(k), max_bin))
    while np.gcd(k, n_out) != 1 and k < max_bin:
        k += 1
    if np.gcd(k, n_out) != 1:
        k = 1

    n_in = osr * n_out
    t = np.arange(n_in, dtype=float) / fs
    fs_out = fs / osr
    fin = k * fs_out / n_out
    signal_in = amplitude * np.sin(2 * np.pi * fin * t)
    return t, signal_in, fin


class CICDecimator:
    def __init__(self, decimation_factor: int, num_stages: int = 3, differential_delay: int = 1):
        self.R = decimation_factor
        self.N = num_stages
        self.M = differential_delay
        self.gain = (self.R * self.M) ** self.N
        self.integrator_states = np.zeros(self.N)
        self.comb_delays = [np.zeros(self.M) for _ in range(self.N)]
        self.sample_count = 0

    def reset(self) -> None:
        self.integrator_states = np.zeros(self.N)
        self.comb_delays = [np.zeros(self.M) for _ in range(self.N)]
        self.sample_count = 0

    def process(self, input_signal: np.ndarray) -> np.ndarray:
        output = []
        for sample in input_signal:
            current = sample
            for i in range(self.N):
                self.integrator_states[i] += current
                current = self.integrator_states[i]

            if (self.sample_count + 1) % self.R == 0:
                comb_input = current
                for i in range(self.N):
                    delayed_sample = self.comb_delays[i][-1]
                    comb_output = comb_input - delayed_sample
                    self.comb_delays[i][1:] = self.comb_delays[i][:-1]
                    self.comb_delays[i][0] = comb_input
                    comb_input = comb_output
                output.append(comb_input / self.gain)
            self.sample_count += 1
        return np.asarray(output, dtype=float)


class DecimationFilter:
    def __init__(self, decimation_factor: int, apply_fir: bool = True, num_stages: int = 3):
        if decimation_factor < 1:
            raise ValueError("decimation_factor must be >= 1")
        self.osr = int(decimation_factor)
        self.apply_fir = apply_fir
        self.R1, self.R2 = self._factor_osr(self.osr)
        self.cic_filter = CICDecimator(self.R1, num_stages=num_stages)
        self.fir_window = None
        if self.R2 > 1 and self.apply_fir:
            taps = 63 if self.R2 <= 8 else 127
            cutoff = 0.45 / self.R2
            self.fir_window = signal.firwin(taps, cutoff, window="hamming")

    @staticmethod
    def _factor_osr(osr: int) -> Tuple[int, int]:
        if osr <= 64:
            return osr, 1
        for candidate in (64, 32, 16, 8, 4, 2):
            if candidate <= osr and osr % candidate == 0:
                return candidate, osr // candidate
        return osr, 1

    def process(self, input_signal: np.ndarray) -> np.ndarray:
        if self.osr == 1:
            return np.asarray(input_signal, dtype=float)

        self.cic_filter.reset()
        cic_output = self.cic_filter.process(np.asarray(input_signal, dtype=float))
        if self.R2 == 1 or len(cic_output) == 0:
            return cic_output

        if not self.apply_fir or self.fir_window is None:
            return cic_output[:: self.R2]

        try:
            return signal.resample_poly(cic_output, up=1, down=self.R2, window=self.fir_window)
        except Exception:
            return cic_output[:: self.R2]


class SNDRAnalyzer:
    @staticmethod
    def analyze_sndr(signal: np.ndarray, fs: float, fin: float, n_harmonics: int = 5) -> Tuple[float, float]:
        result = SNDRAnalyzer.analyze_comprehensive(signal, fs, fin, n_harmonics=n_harmonics)
        return result["sndr_db"], result["enob"]

    @staticmethod
    def analyze_comprehensive(signal: np.ndarray, fs: float, fin: float, n_harmonics: int = 5) -> dict:
        N = len(signal)
        if N < 64:
            return {
                "sndr_db": -100.0,
                "enob": -16.0,
                "sfdr_db": -100.0,
                "thd_db": -100.0,
                "idle_tones": [],
                "harmonics_db": [],
                "dc_level_db": -100.0,
            }

        guard_bins = 1
        window = np.blackman(N)
        windowed = signal * window
        window_power = np.sum(window ** 2) / N
        windowed = windowed / np.sqrt(window_power)

        fft_result = np.fft.rfft(windowed) / N
        psd = np.abs(fft_result) ** 2
        psd[1:-1] *= 2
        freq_bins = np.fft.rfftfreq(N, 1 / fs)
        fundamental_bin = int(np.round(fin * N / fs))
        if fundamental_bin >= len(psd):
            return {
                "sndr_db": -100.0,
                "enob": -16.0,
                "sfdr_db": -100.0,
                "thd_db": -100.0,
                "idle_tones": [],
                "harmonics_db": [],
                "dc_level_db": -100.0,
            }

        signal_start = max(0, fundamental_bin - guard_bins)
        signal_end = min(len(psd), fundamental_bin + guard_bins + 1)
        signal_power = np.sum(psd[signal_start:signal_end])

        dc_power = psd[0]
        dc_level_db = 10 * np.log10(dc_power) if dc_power > 0 else -200.0

        harmonic_powers = []
        harmonic_bins = []
        for h in range(2, n_harmonics + 2):
            harmonic_bin = fundamental_bin * h
            if harmonic_bin < len(psd):
                harm_start = max(0, harmonic_bin - guard_bins)
                harm_end = min(len(psd), harmonic_bin + guard_bins + 1)
                harmonic_powers.append(np.sum(psd[harm_start:harm_end]))
                harmonic_bins.append(harmonic_bin)

        harmonics_db = []
        if signal_power > 0:
            for harm_power in harmonic_powers:
                if harm_power > 0:
                    harmonics_db.append(10 * np.log10(harm_power / signal_power))
                else:
                    harmonics_db.append(-200.0)

        total_harmonic_power = sum(harmonic_powers)
        if signal_power > 0 and total_harmonic_power > 0:
            thd_db = 10 * np.log10(total_harmonic_power / signal_power)
        else:
            thd_db = -200.0

        signal_mask = np.zeros(len(psd), dtype=bool)
        signal_mask[signal_start:signal_end] = True
        distortion_mask = np.zeros(len(psd), dtype=bool)
        distortion_mask[0] = True
        for harm_bin in harmonic_bins:
            harm_start = max(0, harm_bin - guard_bins)
            harm_end = min(len(psd), harm_bin + guard_bins + 1)
            distortion_mask[harm_start:harm_end] = True
        noise_mask = ~(signal_mask | distortion_mask)
        noise_power = np.sum(psd[noise_mask])

        sndr_db = 10 * np.log10(signal_power / noise_power) if signal_power > 0 and noise_power > 0 else -100.0

        spur_mask = ~signal_mask
        spur_mask[0] = False
        if np.any(spur_mask):
            max_spur_power = np.max(psd[spur_mask])
            if signal_power > 0 and max_spur_power > 0:
                sfdr_db = 10 * np.log10(signal_power / max_spur_power)
            else:
                sfdr_db = 100.0
        else:
            sfdr_db = 100.0

        idle_tones = []
        if signal_power > 0:
            max_idle_bin = max(10, fundamental_bin // 10)
            idle_threshold_linear = signal_power * 10 ** (-80.0 / 10)
            for i in range(1, min(max_idle_bin, len(psd))):
                if psd[i] > idle_threshold_linear:
                    is_near_signal = False
                    for check_bin in [fundamental_bin] + harmonic_bins:
                        if abs(i - check_bin) <= guard_bins * 2:
                            is_near_signal = True
                            break
                    if not is_near_signal:
                        idle_tones.append(
                            {
                                "frequency_hz": freq_bins[i],
                                "level_db": 10 * np.log10(psd[i] / signal_power),
                                "bin": i,
                            }
                        )

        enob = (sndr_db - 1.76) / 6.02
        return {
            "sndr_db": sndr_db,
            "enob": enob,
            "sfdr_db": sfdr_db,
            "thd_db": thd_db,
            "harmonics_db": harmonics_db,
            "dc_level_db": dc_level_db,
            "idle_tones": idle_tones,
            "fundamental_power_db": 10 * np.log10(signal_power) if signal_power > 0 else -200.0,
            "noise_floor_db": 10 * np.log10(noise_power / max(1, np.sum(noise_mask))) if noise_power > 0 else -200.0,
        }

    @staticmethod
    def theoretical_enob(order: int, osr: int) -> float:
        if osr <= 0:
            return 0.0
        n_bits = 1
        L = order
        noise_shaping_factor = (2 * L + 1) / (np.pi ** (2 * L))
        snr_db = 6.02 * n_bits + 1.76 + 10 * np.log10(noise_shaping_factor * (osr ** (2 * L + 1)))
        return (snr_db - 1.76) / 6.02


class DeltaSigmaModulator:
    """Base class for delta-sigma modulators."""

    def __init__(self, order: int = 1, osr: int = 64, enable_nonidealities: bool = False, rng_seed: int = None):
        if order > 1:
            raise NotImplementedError("Only first-order loops are implemented")
        self.order = order
        self.osr = osr
        self.enable_nonidealities = enable_nonidealities
        self.rng = np.random.RandomState(rng_seed if rng_seed is not None else 42)
        self.reset()

    def reset(self) -> None:
        if self.order != 1:
            raise NotImplementedError("Only first-order loops are implemented")
        self.state = 0.0
        self.output_history = []

    def process_sample(self, input_sample: float) -> float:
        if self.order != 1:
            raise NotImplementedError("Only first-order loops are implemented")
        feedback = self.output_history[-1] if self.output_history else 0.0
        error = input_sample - feedback
        self.state += error
        if self.enable_nonidealities:
            self.state *= 0.9999
            decision_variable = self.state + 0.01 * self.rng.randn() + 0.005 * self.rng.randn()
        else:
            decision_variable = self.state
        output = 1.0 if decision_variable >= 0 else -1.0
        self.output_history.append(output)
        if len(self.output_history) > 10:
            self.output_history = self.output_history[-10:]
        return output

    def process(self, input_signal: np.ndarray) -> np.ndarray:
        output = np.zeros(len(input_signal))
        for i, sample in enumerate(input_signal):
            output[i] = self.process_sample(sample)
        return output


class PerformanceAnalyzer:
    @staticmethod
    def analyze_signal(signal: np.ndarray, fs: float, fin: float) -> Tuple[float, float]:
        if len(signal) < 64:
            return -100.0, -16.0
        N_analyze = min(len(signal), 4096)
        if len(signal) > N_analyze:
            signal_analyze = signal[-N_analyze:]
        else:
            signal_analyze = signal
        sndr_db, enob = SNDRAnalyzer.analyze_sndr(signal_analyze, fs, fin)
        return sndr_db, enob

    @staticmethod
    def theoretical_enob(order: int, osr: int) -> float:
        return SNDRAnalyzer.theoretical_enob(order, osr)


class FPGAResourceEstimator:
    """Very coarse FPGA resource heuristic."""

    @staticmethod
    def estimate_resources(osr: int, architecture: str = "RC") -> Dict[str, float]:
        osr = max(1, int(osr))
        logic = 120 + 40 * np.log2(osr)
        if architecture.lower() == "tdc":
            logic += 120
        dsp_blocks = 2 if architecture.lower() == "tdc" else 1
        memory_bits = 256 if architecture.lower() == "tdc" else 128
        return {
            "logic_elements": int(round(logic)),
            "dsp_blocks": int(round(dsp_blocks)),
            "memory_bits": int(round(memory_bits)),
        }


def find_maximum_stable_amplitude(architecture_class, config: "SimulationConfig", target_sndr_drop: float = 3.0) -> Dict[str, object]:
    test_amplitudes = np.linspace(0.1, 0.9, 17)
    results = []
    reference_sndr = None

    config_cls = config.__class__

    for amp in test_amplitudes:
        try:
            test_config = config_cls(
                fs=config.fs,
                fin=getattr(config, "fin", None),
                amplitude=amp,
                osr=config.osr,
                order=config.order,
                n_samples=config.n_samples,
                enable_nonidealities=config.enable_nonidealities,
                fpga_family=config.fpga_family,
                rng_seed=config.rng_seed,
            )
            t, x, fin = create_coherent_test_signal(test_config.fs, 1024, test_config.osr, k=7, amplitude=amp)
            test_config.fin = fin
            mod = architecture_class(test_config)
            mod.reset()
            bits = np.array([mod.process_sample(s) for s in x])
            decim = DecimationFilter(test_config.osr)
            y = decim.process(bits)
            fs_out = test_config.fs / test_config.osr
            sndr, enob = SNDRAnalyzer.analyze_sndr(y, fs_out, fin)
            if reference_sndr is None and amp <= 0.3:
                reference_sndr = sndr
            sndr_drop = reference_sndr - sndr if reference_sndr is not None else 0.0
            stable = sndr_drop <= target_sndr_drop and sndr > 20
        except Exception:
            sndr, enob, stable, fin = -100.0, -16.0, False, getattr(config, "fin", 0.0)
        results.append({
            "amplitude": amp,
            "sndr_db": sndr,
            "enob": enob,
            "stable": bool(stable),
            "test_frequency": fin,
        })

    stable_amplitudes = [r["amplitude"] for r in results if r["stable"]]
    msa = max(stable_amplitudes) if stable_amplitudes else test_amplitudes[0]
    stable_sndr_values = [r["sndr_db"] for r in results if r["stable"]]
    peak_sndr = max(stable_sndr_values) if stable_sndr_values else -100.0
    if "Sousa" in architecture_class.__name__ or "TDC" in architecture_class.__name__:
        expected_msa = 0.5
        loop_order = 1
    else:
        expected_msa = 0.3
        loop_order = 2
    return {
        "msa": msa,
        "peak_sndr": peak_sndr,
        "reference_sndr": reference_sndr if reference_sndr is not None else -100.0,
        "expected_msa": expected_msa,
        "loop_order": loop_order,
        "samples": results,
    }


def get_safe_test_amplitude(architecture_class, config: "SimulationConfig", safety_margin: float = 0.1) -> float:
    arch_name = architecture_class.__name__
    if "SousaFirstOrderRC" in arch_name:
        estimated_msa = 0.5
    elif "TDC" in arch_name:
        estimated_msa = 0.45
    else:
        estimated_msa = 0.3
    safe_amplitude = estimated_msa * (1.0 - safety_margin)
    safe_amplitude = min(safe_amplitude, 0.6)
    safe_amplitude = max(safe_amplitude, 0.1)
    return safe_amplitude
