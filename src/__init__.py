"""Delta-Sigma ADC Simulator Package."""

from .modulators import (
    DeltaSigmaModulator,
    RCDeltaSigma,
    HybridTDCDeltaSigma,
    MultibitDeltaSigma,
    create_modulator
)

from .filters import (
    CICFilter,
    HalfbandFIR,
    PolyphaseFIR,
    EllipticIIR,
    FilterChain,
    create_filter_chain
)

from .tdc_models import (
    TDCModel,
    VernieTDC
)

from .signals import (
    generate_sine,
    generate_two_tone,
    generate_step,
    generate_ramp,
    add_clock_jitter
)

from .analysis import (
    analyze_spectrum,
    calculate_enob,
    calculate_snr,
    calculate_sinad,
    calculate_thd,
    calculate_sfdr
)

from .simulator import (
    DeltaSigmaSimulator,
    create_example_configurations
)

from .plotting import (
    plot_spectrum,
    plot_time_domain,
    plot_ntf,
    plot_enob_vs_osr,
    plot_performance_summary,
    plot_architecture_comparison,
    create_summary_report
)

__version__ = '1.0.0'
__all__ = [
    'DeltaSigmaSimulator',
    'create_modulator',
    'create_filter_chain',
    'TDCModel',
    'VernieTDC',
    'generate_sine',
    'analyze_spectrum',
    'plot_spectrum',
    'plot_performance_summary',
    'create_example_configurations'
]
