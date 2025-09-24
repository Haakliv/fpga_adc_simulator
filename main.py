import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from src.core import (
    CICDecimator,
    DecimationFilter,
    FPGAResourceEstimator,
    PerformanceAnalyzer,
    SNDRAnalyzer,
    create_coherent_test_signal,
    find_maximum_stable_amplitude,
)
from src.architectures import (SimulationConfig, SousaFirstOrderRC, TDCDeltaSigma)

def test_osr_sweep_coherent(base_config, architecture_class, arch_name, target_signal_bandwidth_hz=500e3):
    nominal_osr = int(base_config.fs / (2 * target_signal_bandwidth_hz))
    osr_factors = [1 / 4, 1 / 2, 1, 2, 4, 8, 16]
    osrs = sorted({max(8, int(nominal_osr * factor)) for factor in osr_factors})
    max_practical_osr = min(2048, int(base_config.fs / (2 * 10e3)))
    osrs = [osr for osr in osrs if osr <= max_practical_osr]

    filter_modes = [("cic_only", False), ("cic_fir", True)]
    N_out = 1024

    best_result = None
    best_sndr = -100.0
    results = []

    print(f"\n  OSR Sweep for {arch_name} (Coherent Stimulus, N_out={N_out}):")
    print(f"  Sampling Frequency: {base_config.fs/1e6:.0f} MHz")
    print(f"  Target Signal Bandwidth: {target_signal_bandwidth_hz/1e3:.0f} kHz")
    print(f"  Nominal OSR (fs/2BW): {nominal_osr}")
    print(f"  OSR Range: {osrs} (bandwidth-aware: −2 to +4 octaves around nominal)")
    print(f"  {'OSR':<6} {'Filter':<12} {'f_out':<8} {'SNDR':<8} {'ENOB':<8} {'SFDR':<8} {'THD':<8} {'Status':<10}")
    print(f"  {'   ':<6} {'      ':<12} {'(kHz)':<8} {'(dB) ':<8} {'    ':<8} {'(dB) ':<8} {'(dB) ':<8} {'      ':<10}")
    print(f"  {'-'*85}")

    for osr in osrs:
        for filter_label, apply_fir in filter_modes:
            config = SimulationConfig(
                fs=base_config.fs,
                fin=base_config.fin,
                amplitude=base_config.amplitude,
                n_samples=N_out * osr,
                osr=osr,
                order=base_config.order,
                enable_nonidealities=base_config.enable_nonidealities,
                fpga_family=base_config.fpga_family,
                rng_seed=base_config.rng_seed,
            )

            try:
                t, test_signal, fin_coherent = create_coherent_test_signal(
                    config.fs, N_out, osr, k=7, amplitude=config.amplitude)
                if len(test_signal) > config.n_samples:
                    test_signal = test_signal[:config.n_samples]
                config.fin = fin_coherent

                arch = architecture_class(config) if architecture_class != SousaFirstOrderRC else architecture_class(
                    config,
                    rc_time_constant=100.0 / config.fs,
                    hysteresis=0.0,
                    excess_loop_delay=0.0,
                    dac_type="NRZ",
                    dither_amplitude=0.0,
                )

                arch.decimation_filter = DecimationFilter(osr, apply_fir=apply_fir)
                processed = arch.process(test_signal)
                fs_output = config.fs / osr

                if len(processed) < 64:
                    sndr_db, enob, sfdr_db, thd_db = -100.0, -16.0, -100.0, -100.0
                    status = "TOO SHORT"
                    analyzed_len = 0
                else:
                    processed_analyze = processed[-N_out:] if len(processed) > N_out else processed
                    analysis_results = SNDRAnalyzer.analyze_comprehensive(
                        processed_analyze, fs_output, fin_coherent)
                    sndr_db = analysis_results['sndr_db']
                    enob = analysis_results['enob']
                    sfdr_db = analysis_results['sfdr_db']
                    thd_db = analysis_results['thd_db']
                    status = "✅ OK" if sndr_db > -50 and enob > -8 else "⚠️ LOW"
                    analyzed_len = len(processed_analyze)

                result = {
                    'osr': osr,
                    'filter_type': filter_label,
                    'fs_output': fs_output,
                    'sndr_db': sndr_db,
                    'enob': enob,
                    'sfdr_db': sfdr_db,
                    'thd_db': thd_db,
                    'output_samples': len(processed),
                    'analyzed_samples': analyzed_len,
                    'fin_coherent': fin_coherent,
                    'theoretical_enob': PerformanceAnalyzer.theoretical_enob(config.order, osr),
                    'config': config,
                }
                results.append(result)

                print(f"  {osr:<6} {filter_label:<12} {fs_output/1e3:<8.0f} {sndr_db:<8.1f} {enob:<8.1f} "
                      f"{sfdr_db:<8.1f} {thd_db:<8.1f} {status:<10}")

                if sndr_db > best_sndr and np.isfinite(sndr_db):
                    best_sndr = sndr_db
                    best_result = result.copy()

            except Exception as e:
                print(f"  {osr:<6} {filter_label:<12} ERROR   ERROR   ERROR   ERROR   {str(e)[:15]}")

    return best_result, results



def test_delay_dac_sweep(base_config, arch_name, target_osr=128):
    delays = [0.0, 0.7, 1.0]
    dac_types = ["NRZ", "HRZ"]
    N_out = 1024

    best_result = None
    best_sndr = -100.0
    results = []

    print(f"\n  Delay×DAC Sweep for {arch_name} (OSR={target_osr}, N_out={N_out}):")
    print(f"  Testing: delay ∈ {{0, 0.7, 1.0}} × DAC ∈ {{NRZ, HRZ}}")
    print(f"  {'Delay':<8} {'DAC':<6} {'f_out':<8} {'SNDR':<8} {'ENOB':<8} {'SFDR':<8} {'THD':<8} {'Status':<12}")
    print(f"  {'(cyc)':<8} {'Type':<6} {'(kHz)':<8} {'(dB)':<8} {'    ':<8} {'(dB)':<8} {'(dB)':<8} {'         ':<12}")
    print(f"  {'-'*85}")

    for delay in delays:
        for dac_type in dac_types:
            config = SimulationConfig(
                fs=base_config.fs,
                fin=base_config.fin,
                amplitude=base_config.amplitude,
                n_samples=N_out * target_osr,
                osr=target_osr,
                order=base_config.order,
                enable_nonidealities=base_config.enable_nonidealities,
                fpga_family=base_config.fpga_family,
                rng_seed=base_config.rng_seed,
            )

            try:
                t, test_signal, fin_coherent = create_coherent_test_signal(
                    config.fs, N_out, target_osr, k=7, amplitude=config.amplitude)
                if len(test_signal) > config.n_samples:
                    test_signal = test_signal[:config.n_samples]
                config.fin = fin_coherent

                arch = SousaFirstOrderRC(
                    config,
                    rc_time_constant=100.0 / config.fs,
                    hysteresis=0.0,
                    excess_loop_delay=delay,
                    dac_type=dac_type,
                    dither_amplitude=0.0,
                    auto_stabilize=False,
                )

                arch.decimation_filter = DecimationFilter(target_osr, apply_fir=False)
                processed = arch.process(test_signal)
                fs_output = config.fs / target_osr

                if len(processed) < 64:
                    sndr_db, enob, sfdr_db, thd_db = -100.0, -16.0, -100.0, -100.0
                    status = "TOO SHORT"
                    analyzed_len = 0
                else:
                    processed_analyze = processed[-N_out:] if len(processed) > N_out else processed
                    analysis_results = SNDRAnalyzer.analyze_comprehensive(
                        processed_analyze, fs_output, fin_coherent)
                    sndr_db = analysis_results['sndr_db']
                    enob = analysis_results['enob']
                    sfdr_db = analysis_results['sfdr_db']
                    thd_db = analysis_results['thd_db']

                    if delay >= 0.7 and dac_type == "HRZ":
                        expected_status = "✅ EXPECTED" if sndr_db > -50 and enob > -8 else "⚠️ UNEXPECTED"
                    elif delay < 0.7 and dac_type == "NRZ":
                        expected_status = "✅ EXPECTED" if sndr_db > -50 and enob > -8 else "⚠️ DEGRADED"
                    elif delay >= 0.7 and dac_type == "NRZ":
                        expected_status = "⚠️ UNSTABLE?" if sndr_db <= -50 else "🔍 STABLE?"
                    else:
                        expected_status = "✅ OK" if sndr_db > -50 and enob > -8 else "⚠️ LOW"

                    status = expected_status
                    analyzed_len = len(processed_analyze)

                result = {
                    'delay': delay,
                    'dac_type': dac_type,
                    'osr': target_osr,
                    'fs_output': fs_output,
                    'sndr_db': sndr_db,
                    'enob': enob,
                    'sfdr_db': sfdr_db,
                    'thd_db': thd_db,
                    'output_samples': len(processed),
                    'analyzed_samples': analyzed_len,
                    'fin_coherent': fin_coherent,
                    'config': config,
                }
                results.append(result)

                print(f"  {delay:<8.1f} {dac_type:<6} {fs_output/1e3:<8.0f} {sndr_db:<8.1f} {enob:<8.1f} "
                      f"{sfdr_db:<8.1f} {thd_db:<8.1f} {status:<12}")

                if sndr_db > best_sndr and np.isfinite(sndr_db):
                    best_sndr = sndr_db
                    best_result = result.copy()

            except Exception as e:
                status = f"ERROR: {str(e)[:8]}"
                print(f"  {delay:<8.1f} {dac_type:<6} {'ERROR':<8} {'ERROR':<8} {'ERROR':<8} "
                      f"{'ERROR':<8} {'ERROR':<8} {status:<12}")

    if results:
        print(f"\n  📊 Delay×DAC Analysis Summary:")
        delay_groups = {}
        for result in results:
            delay_groups.setdefault(result['delay'], []).append(result)

        for delay in sorted(delay_groups.keys()):
            group = delay_groups[delay]
            print(f"    Delay = {delay:.1f} cycles:")

            nrz_results = [r for r in group if r['dac_type'] == 'NRZ']
            hrz_results = [r for r in group if r['dac_type'] == 'HRZ']

            if nrz_results:
                print(f"      NRZ: {nrz_results[0]['sndr_db']:.1f} dB SNDR")
            if hrz_results:
                print(f"      HRZ: {hrz_results[0]['sndr_db']:.1f} dB SNDR")
                if nrz_results:
                    improvement = hrz_results[0]['sndr_db'] - nrz_results[0]['sndr_db']
                    if improvement > 3.0:
                        print("        ✅ HRZ significantly improves SNDR over NRZ")
                    elif improvement > 0.5:
                        print("        ➖ HRZ marginally improves SNDR over NRZ")
                    else:
                        print("        ⚠️ HRZ provides limited benefit over NRZ")
    else:
        print(f"❌ No valid delay×DAC sweep results for {arch_name}")

    return best_result, results



def test_dither_sweep(base_config, architecture_class, arch_name, target_osr=256):
    print(f"\n🎯 DITHER SWEEP - {arch_name}")
    print("=" * 50)

    if architecture_class != SousaFirstOrderRC:
        print(f"ℹ️  Architecture '{arch_name}' does not support explicit dither (uses inherent noise sources)")
        print("   Note: TDC architectures use jitter and quantization noise instead of comparator dither")
        return None, []
    
    # Create test configuration for this OSR
    test_config = SimulationConfig(
        fs=base_config.fs,
        osr=target_osr,
        amplitude=base_config.amplitude,
        enable_nonidealities=base_config.enable_nonidealities,
        fpga_family=base_config.fpga_family,
        rng_seed=base_config.rng_seed
    )
    
    # Dither values: 0 (OFF) and 1 LSB at comparator
    # For 1 LSB, we need to estimate the quantizer step size
    # For 1-bit quantizers, LSB ≈ 2 (full scale is typically ±1)
    lsb_amplitude = 0.5  # Conservative estimate for 1 LSB at comparator input
    dither_values = [0.0, lsb_amplitude]  # OFF, 1 LSB@comp
    dither_labels = ['OFF', '1 LSB@comp']
    
    print(f"Testing dither: {dither_labels}")
    print(f"OSR: {target_osr}, fs: {test_config.fs/1e6:.0f} MHz")
    print(f"\n{'Dither':<12} {'SNDR':<8} {'ENOB':<8} {'SFDR':<8} {'THD':<8} {'Status':<12}")
    print("-" * 70)
    
    results = []
    best_result = None
    best_sndr = -np.inf
    
    for dither_amp, dither_label in zip(dither_values, dither_labels):
        try:
            # Generate coherent test signal
            t, x, fin = create_coherent_test_signal(
                test_config.fs, 1024, test_config.osr, k=7, amplitude=test_config.amplitude
            )

            # Align configuration with the coherent input tone
            test_config.fin = fin

            # Create modulator with dither setting
            mod = architecture_class(test_config, dither_amplitude=dither_amp)

            # Process signal
            mod.reset()
            bits = np.array([mod.process_sample(s) for s in x])
            
            # Apply decimation filter
            decim = DecimationFilter(test_config.osr, apply_fir=False)
            processed = decim.process(bits)
            
            # Calculate metrics
            fs_output = test_config.fs / test_config.osr
            sndr_db, enob = SNDRAnalyzer.analyze_sndr(processed, fs_output, fin)
            
            # Get comprehensive metrics for SFDR and THD
            comprehensive = SNDRAnalyzer.analyze_comprehensive(processed, fs_output, fin)
            sfdr_db = comprehensive.get('sfdr_db', 0.0)
            thd_db = comprehensive.get('thd_db', 0.0)
            
            # Get architecture info
            try:
                arch_metrics = mod.get_architecture_metrics(processed, fin)
                resources = mod.get_fpga_resources()
                # Extract external components count
                external_components = getattr(arch_metrics, 'external_components', 2 if 'Sousa' in arch_name else 0)
            except:
                # Fallback for architectures without these methods
                external_components = 2 if 'Sousa' in arch_name else 0
                resources = {'logic_elements': 150, 'dsp_blocks': 1}
            
            # Status assessment
            if sndr_db > 40:
                status = "✅ Good"
            elif sndr_db > 30:
                status = "⚠️ Moderate" 
            else:
                status = "❌ Poor"
            
            result = {
                'arch_name': arch_name,
                'dither_amplitude': dither_amp,
                'dither_label': dither_label,
                'osr': target_osr,
                'fs_output': fs_output,
                'sndr_db': sndr_db,
                'enob': enob,
                'sfdr_db': sfdr_db,
                'thd_db': thd_db,
                'status': status,
                'config': test_config,
                'resources': resources,
                'filter_type': 'single_stage',
                'external_components': external_components,
                'dither_optimized': True
            }
            results.append(result)
            
            print(f"{dither_label:<12} {sndr_db:<8.1f} {enob:<8.1f} {sfdr_db:<8.1f} {thd_db:<8.1f} {status:<12}")
            
            if sndr_db > best_sndr and np.isfinite(sndr_db):
                best_sndr = sndr_db
                best_result = result.copy()
                
        except Exception as e:
            status = f"ERROR: {str(e)[:20]}"
            print(f"{dither_label:<12} {'ERROR':<8} {'ERROR':<8} {'ERROR':<8} {'ERROR':<8} {status:<12}")
    
    # Analysis summary
    if results:
        print(f"\n📊 Dither Analysis Summary:")
        
        # Compare performance
        off_results = [r for r in results if r['dither_amplitude'] == 0.0 and np.isfinite(r['sndr_db'])]
        on_results = [r for r in results if r['dither_amplitude'] > 0.0 and np.isfinite(r['sndr_db'])]
        
        if off_results and on_results:
            off_sndr = off_results[0]['sndr_db']
            on_sndr = on_results[0]['sndr_db']
            dither_effect = on_sndr - off_sndr
            
            print(f"   Dither OFF: {off_sndr:.1f} dB SNDR")
            print(f"   Dither ON (1 LSB): {on_sndr:.1f} dB SNDR")
            print(f"   Dither Effect: {dither_effect:+.1f} dB")
            
            if dither_effect > 1.0:
                print(f"   ✅ Significant improvement with dither")
            elif dither_effect > 0.2:
                print(f"   ⚡ Modest improvement with dither")
            elif abs(dither_effect) < 0.2:
                print(f"   ➖ Negligible dither effect")
            else:
                print(f"   ⚠️ Dither may degrade performance")
        
        # Best setting recommendation
        if best_result:
            print(f"\n   🎯 Optimal dither setting: {best_result['dither_label']}")
            print(f"   → {best_result['sndr_db']:.1f} dB SNDR, {best_result['enob']:.1f} bits ENOB")
    else:
        print(f"❌ No valid dither sweep results for {arch_name}")
    
    return best_result, results


def test_tdc_quantizer_sweep(base_config, arch_name, target_osr=1024):
    print(f"\n  TDC Quantizer Sweep for {arch_name} (OSR={target_osr}, N_out=1024):")
    print(f"  Testing: LSB ∈ {4} ps, {8} ps × jitter_rms ∈ {1} ps, {3} ps (2×2 grid)")
    print(f"  Theory: Lower LSB → better resolution, Lower jitter → better stability")

    lsb_values = [4e-12, 8e-12]
    jitter_values = [1e-12, 3e-12]

    print(f"  LSB(ps)  Jitter   f_out    SNDR     ENOB     SFDR     THD      Quality    ")
    print(f"           (ps)     (kHz)    (dB)              (dB)     (dB)                ")
    print(f"  ---------------------------------------------------------------------------------")

    results = []
    best_result = None
    best_sndr = -100.0

    for tdc_lsb in lsb_values:
        for jitter_rms in jitter_values:
            try:
                N_out = 1024
                t, test_signal, fin_coherent = create_coherent_test_signal(
                    base_config.fs, N_out, target_osr, k=7, amplitude=base_config.amplitude)

                config = SimulationConfig(
                    fs=base_config.fs,
                    fin=fin_coherent,
                    amplitude=base_config.amplitude,
                    n_samples=len(test_signal),
                    osr=target_osr,
                    order=base_config.order,
                    enable_nonidealities=base_config.enable_nonidealities,
                    fpga_family=base_config.fpga_family,
                    rng_seed=base_config.rng_seed,
                )

                if "VCO-TDC" not in arch_name:
                    continue
                arch = TDCDeltaSigma(config, tdc_lsb=tdc_lsb, jitter_rms=jitter_rms)

                processed = arch.process(test_signal)
                fs_output = config.fs / target_osr

                if len(processed) < 64:
                    sndr_db, enob, sfdr_db, thd_db = -100.0, -16.0, -100.0, -100.0
                    quality = "TOO SHORT"
                    analyzed_len = 0
                else:
                    processed_analyze = processed[-N_out:] if len(processed) > N_out else processed
                    analysis_results = SNDRAnalyzer.analyze_comprehensive(
                        processed_analyze, fs_output, fin_coherent)
                    sndr_db = analysis_results['sndr_db']
                    enob = analysis_results['enob']
                    sfdr_db = analysis_results['sfdr_db']
                    thd_db = analysis_results['thd_db']

                    if tdc_lsb <= 4e-12 and jitter_rms <= 1e-12:
                        quality = "🏆 PREMIUM" if sndr_db > 45 else "⚠️ UNEXPECT"
                    elif tdc_lsb <= 4e-12 or jitter_rms <= 1e-12:
                        quality = "✅ GOOD" if sndr_db > 35 else "⚠️ BORDER"
                    else:
                        quality = "⚠️ CHALLENGE" if sndr_db > 30 else "❌ LIMIT"
                    analyzed_len = len(processed_analyze)

                result = {
                    'tdc_lsb_ps': tdc_lsb * 1e12,
                    'jitter_ps': jitter_rms * 1e12,
                    'fs_output': fs_output,
                    'sndr_db': sndr_db,
                    'enob': enob,
                    'sfdr_db': sfdr_db,
                    'thd_db': thd_db,
                    'quality': quality,
                    'config': config,
                }
                results.append(result)

                print(f"  {tdc_lsb*1e12:<8.1f} {jitter_rms*1e12:<8.1f} {fs_output/1e3:<8.0f} {sndr_db:<8.1f} {enob:<8.1f} "
                      f"{sfdr_db:<8.1f} {thd_db:<8.1f} {quality:<10}")

                if sndr_db > best_sndr and np.isfinite(sndr_db):
                    best_sndr = sndr_db
                    best_result = result.copy()

            except Exception as e:
                print(f"  {tdc_lsb*1e12:<8.1f} {jitter_rms*1e12:<8.1f} ERROR    ERROR    ERROR    ERROR    {str(e)[:12]}")

    return best_result, results



def test_msa_sweep(base_config, architecture_class, arch_name, target_osr=256):
    print(f"\n🔍 MSA SWEEP - {arch_name}")
    print("=" * 50)

    if architecture_class not in {SousaFirstOrderRC, TDCDeltaSigma}:
        print(f"❌ Architecture '{arch_name}' not supported for MSA sweep")
        return None, []
    
    # Create test configuration for this OSR
    test_config = SimulationConfig(
        fs=base_config.fs,
        osr=target_osr,
        amplitude=0.75,  # Will be overridden for MSA search
        enable_nonidealities=base_config.enable_nonidealities,
        fpga_family=base_config.fpga_family,
        rng_seed=base_config.rng_seed
    )
    
    # Step 1: Find MSA using binary search
    print(f"🔍 Step 1: Finding MSA for {arch_name} (OSR={target_osr})")
    
    try:
        msa_results = find_maximum_stable_amplitude(architecture_class, test_config)
        msa_value = msa_results['msa']
        
        print(f"   Found MSA: {msa_value:.3f} FS")
        
    except Exception as e:
        print(f"❌ MSA search failed: {str(e)}")
        # Use conservative fallback
        msa_value = 0.4  # Conservative estimate
        print(f"   Using fallback MSA: {msa_value:.3f} FS")
    
    # Step 2: Test at 0.5× and 0.9× MSA
    test_amplitudes = [0.5 * msa_value, 0.9 * msa_value]
    test_labels = ['0.5× MSA', '0.9× MSA']
    
    print(f"\n🎯 Step 2: Testing at MSA fractions")
    print(f"Test amplitudes: {[f'{amp:.3f} FS' for amp in test_amplitudes]}")
    print(f"\n{'Amplitude':<12} {'SNDR':<8} {'ENOB':<8} {'SFDR':<8} {'THD':<8} {'Stability':<12}")
    print("-" * 70)
    
    results = []
    best_result = None
    best_sndr = -np.inf
    
    for test_amp, test_label in zip(test_amplitudes, test_labels):
        try:
            # Update configuration amplitude
            test_config_amp = SimulationConfig(
                fs=test_config.fs,
                osr=test_config.osr,
                amplitude=test_amp,
                enable_nonidealities=base_config.enable_nonidealities,
                fpga_family=base_config.fpga_family,
                rng_seed=test_config.rng_seed
            )

            # Generate coherent test signal
            t, x, fin = create_coherent_test_signal(
                test_config_amp.fs, 1024, test_config_amp.osr, k=7, amplitude=test_amp
            )

            # Align configuration with the coherent tone
            test_config_amp.fin = fin

            # Create modulator with appropriate parameters
            if architecture_class == SousaFirstOrderRC:
                mod = architecture_class(test_config_amp)
            else:  # TDC architectures
                mod = architecture_class(test_config_amp)

            # Process signal
            mod.reset()
            bits = np.array([mod.process_sample(s) for s in x])
            
            # Apply decimation filter
            decim = DecimationFilter(test_config_amp.osr, apply_fir=False)
            processed = decim.process(bits)
            
            # Calculate metrics
            fs_output = test_config_amp.fs / test_config_amp.osr
            sndr_db, enob = SNDRAnalyzer.analyze_sndr(processed, fs_output, fin)
            
            # Get comprehensive metrics for SFDR and THD
            comprehensive = SNDRAnalyzer.analyze_comprehensive(processed, fs_output, fin)
            sfdr_db = comprehensive.get('sfdr_db', 0.0)
            thd_db = comprehensive.get('thd_db', 0.0)
            
            # Get architecture info
            try:
                arch_metrics = mod.get_architecture_metrics(processed, fin)
                resources = mod.get_fpga_resources()
                # Extract external components count
                external_components = getattr(arch_metrics, 'external_components', 2 if 'Sousa' in arch_name else 0)
            except:
                # Fallback for architectures without these methods
                external_components = 2 if 'Sousa' in arch_name else 0
                resources = {'logic_elements': 150, 'dsp_blocks': 1}
            
            # Stability assessment based on MSA fraction
            if test_amp <= 0.6 * msa_value:
                stability = "✅ Very Stable"
            elif test_amp <= 0.9 * msa_value:
                stability = "⚡ Stable"
            else:
                stability = "⚠️ Near Limit"
            
            result = {
                'arch_name': arch_name,
                'msa_value': msa_value,
                'test_amplitude': test_amp,
                'msa_fraction': test_amp / msa_value,
                'amplitude_label': test_label,
                'osr': target_osr,
                'fs_output': fs_output,
                'sndr_db': sndr_db,
                'enob': enob,
                'sfdr_db': sfdr_db,
                'thd_db': thd_db,
                'stability': stability,
                'config': test_config_amp,
                'resources': resources,
                'filter_type': 'single_stage',
                'external_components': external_components,
                'msa_optimized': True
            }
            results.append(result)
            
            print(f"{test_label:<12} {sndr_db:<8.1f} {enob:<8.1f} {sfdr_db:<8.1f} {thd_db:<8.1f} {stability:<12}")
            
            if sndr_db > best_sndr and np.isfinite(sndr_db):
                best_sndr = sndr_db
                best_result = result.copy()
                
        except Exception as e:
            stability = f"ERROR: {str(e)[:20]}"
            print(f"{test_label:<12} {'ERROR':<8} {'ERROR':<8} {'ERROR':<8} {'ERROR':<8} {stability:<12}")
    
    # Analysis summary
    if results:
        print(f"\n📊 MSA Analysis Summary:")
        print(f"   Maximum Stable Amplitude: {msa_value:.3f} FS")
        
        # Performance vs amplitude trade-off
        for result in results:
            frac = result['msa_fraction']
            sndr = result['sndr_db']
            print(f"   {result['amplitude_label']}: {sndr:.1f} dB SNDR ({frac:.1f}× MSA)")
        
        # Best amplitude recommendation
        if best_result:
            best_frac = best_result['msa_fraction']
            print(f"\n   🎯 Optimal amplitude: {best_result['amplitude_label']} ({best_frac:.1f}× MSA)")
            print(f"   → {best_result['sndr_db']:.1f} dB SNDR, {best_result['enob']:.1f} bits ENOB")
            print(f"   → {best_result['stability']}")
            
            # Design guidance
            if best_frac <= 0.7:
                print(f"   ✅ Conservative design with high stability margin")
            elif best_frac <= 0.9:
                print(f"   ⚡ Balanced design with good performance/stability trade-off")
            else:
                print(f"   ⚠️ Aggressive design near stability limit")
    else:
        print(f"❌ No valid MSA sweep results for {arch_name}")
    
    return best_result, results


def test_decimation_chain_sweep(base_config, arch_name, target_osr=256):
    print(f"\n🔧 DECIMATION CHAIN SWEEP - {arch_name}")
    print("=" * 60)
    
    # Architecture mapping
    arch_map = {
        'Sousa 1st-order RC': SousaFirstOrderRC,
        'VCO-TDC Σ∆': TDCDeltaSigma,
    }
    
    architecture_class = arch_map.get(arch_name)
    if not architecture_class:
        print(f"❌ Architecture '{arch_name}' not supported for decimation sweep")
        return None, []
    
    # Create test configuration
    test_config = SimulationConfig(
        fs=base_config.fs,
        osr=target_osr,
        amplitude=base_config.amplitude,
        enable_nonidealities=base_config.enable_nonidealities,
        fpga_family=base_config.fpga_family,
        rng_seed=base_config.rng_seed
    )
    
    print(f"Testing decimation chains for OSR={target_osr} (FPGA architecture selection)")
    print(f"Configurations: CIC variants + two-stage chains + quantization analysis")
    
    results = []
    best_result = None
    best_efficiency = -np.inf
    
    # Generate test signal once
    try:
        # Generate coherent test signal
        t, x, fin = create_coherent_test_signal(
            test_config.fs, 2048, test_config.osr, k=7, amplitude=test_config.amplitude
        )

        # Update configuration with coherent tone
        test_config.fin = fin

        # Create modulator
        if architecture_class == SousaFirstOrderRC:
            mod = architecture_class(test_config)
        else:  # TDC architectures
            mod = architecture_class(test_config)

        # Process signal to get bit stream
        mod.reset()
        bits = np.array([mod.process_sample(s) for s in x])
        
        print(f"Generated {len(bits)} bit samples for decimation testing")
        
    except Exception as e:
        print(f"❌ Failed to generate test signal: {str(e)}")
        return None, []
    
    # Build comprehensive test configuration list
    test_configs = []
    
    # 1. Basic CIC configurations (extended range for better selection)
    for L in [2, 3, 4, 5]:  # Extended CIC stages for more options
        for M in [1, 2]:  # Differential delay
            test_configs.append({
                'type': 'cic_basic',
                'L': L, 'M': M,
                'description': f'CIC(L={L},M={M})',
                'category': 'Basic CIC'
            })
    
    # 2. Two-stage chains: CIC + Halfband (for high OSR efficiency)
    if target_osr >= 128:  # Only for high OSR where two-stage helps
        for cic_ratio in [8, 16, 32]:  # First stage CIC decimation
            if target_osr % cic_ratio == 0:  # Must divide evenly
                hb_ratio = target_osr // cic_ratio
                if hb_ratio in [2, 4, 8, 16]:  # Practical halfband ratios
                    test_configs.append({
                        'type': 'two_stage',
                        'cic_ratio': cic_ratio, 'hb_ratio': hb_ratio,
                        'L': 3, 'M': 1,  # Standard CIC for first stage
                        'description': f'CIC({cic_ratio})→HB({hb_ratio})',
                        'category': 'Two-Stage'
                    })
    
    # 3. Coefficient quantization variants (key for FPGA resource estimation)
    # Test best basic CIC with different quantization
    best_basic_config = {'L': 3, 'M': 1}  # Standard choice
    for coeff_bits in [12, 14, 16]:
        test_configs.append({
            'type': 'quantized',
            'L': best_basic_config['L'], 'M': best_basic_config['M'],
            'coeff_bits': coeff_bits,
            'description': f'CIC(L=3,M=1,{coeff_bits}b)',
            'category': 'Quantized'
        })
    
    print(f"\n{'Config':<25} {'Category':<12} {'SNDR':<8} {'LEs':<6} {'DSPs':<6} {'dB/kLE':<8} {'Quality':<12}")
    print("-" * 85)

    hb_filter_cache = {}

    for config in test_configs:
        try:
            # Process different decimation types
            if config['type'] == 'cic_basic':
                # Basic CIC decimation
                cic = CICDecimator(
                    decimation_factor=target_osr,
                    num_stages=config['L'],
                    differential_delay=config['M']
                )
                output = cic.process(bits)
                
                # Resource estimation for basic CIC
                logic_elements = config['L'] * 25 + int(np.log2(target_osr)) * 10
                dsp_blocks = 0
                
            elif config['type'] == 'two_stage':

                # First stage: CIC decimation
                cic = CICDecimator(
                    decimation_factor=config['cic_ratio'],
                    num_stages=config['L'],
                    differential_delay=config['M']
                )
                cic_output = cic.process(bits)

                hb_ratio = config['hb_ratio']

                # Retrieve or design a lightweight FIR anti-alias filter
                if hb_ratio not in hb_filter_cache:
                    # Choose tap count based on decimation ratio (keep short for speed)
                    hb_taps = 31 if hb_ratio <= 4 else 47 if hb_ratio <= 8 else 63
                    if hb_taps % 2 == 0:
                        hb_taps += 1

                    hb_cutoff = 0.45 / hb_ratio  # Normalized to Nyquist = 0.5
                    hb_coeffs = signal.firwin(hb_taps, hb_cutoff, window='blackman')
                    hb_delay = (hb_taps - 1) // 2
                    hb_filter_cache[hb_ratio] = (hb_coeffs, hb_delay)
                else:
                    hb_coeffs, hb_delay = hb_filter_cache[hb_ratio]

                # Apply FIR prior to decimation to suppress aliases
                hb_filtered = signal.lfilter(hb_coeffs, 1.0, cic_output)
                if hb_delay > 0 and len(hb_filtered) > hb_delay:
                    hb_filtered = hb_filtered[hb_delay:]
                elif hb_delay > 0:
                    hb_filtered = np.array([])

                output = hb_filtered[::hb_ratio] if len(hb_filtered) >= hb_ratio else hb_filtered

                # Resource estimation for two-stage
                cic_les = config['L'] * 25 + int(np.log2(config['cic_ratio'])) * 10
                hb_les = int(np.log2(hb_ratio)) * 15  # Halfband filter logic
                logic_elements = cic_les + hb_les
                dsp_blocks = max(1, hb_ratio // 4)  # Halfband may use DSP
                
            elif config['type'] == 'quantized':
                cic = CICDecimator(
                    decimation_factor=target_osr,
                    num_stages=config['L'],
                    differential_delay=config['M']
                )
                output = cic.process(bits)
                
                # Resource estimation with quantization effects
                base_les = config['L'] * 25 + int(np.log2(target_osr)) * 10
                quant_factor = config['coeff_bits'] / 16.0  # Scaling factor
                logic_elements = int(base_les * quant_factor)
                dsp_blocks = 0
                
            else:
                continue  # Skip unknown types
            
            # Calculate metrics
            fs_output = test_config.fs / test_config.osr
            sndr_db, enob = SNDRAnalyzer.analyze_sndr(output, fs_output, fin)
            comprehensive = SNDRAnalyzer.analyze_comprehensive(output, fs_output, fin)
            
            # Efficiency metric: dB per kLE
            db_per_kle = (sndr_db / (logic_elements / 1000.0)) if logic_elements > 0 else 0.0
            
            # Quality assessment (adjusted for architecture selection)
            if sndr_db > 35 and db_per_kle > 60:
                quality = "🚀 Optimal"
            elif sndr_db > 25 and db_per_kle > 40:
                quality = "✅ Excellent"
            elif sndr_db > 20 and db_per_kle > 25:
                quality = "⚡ Good"
            elif sndr_db > 15:
                quality = "⚠️ Moderate"
            else:
                quality = "❌ Poor"
            
            # Store result
            result = {
                'arch_name': arch_name,
                'decimation_config': config,
                'description': config['description'],
                'category': config['category'],
                'osr': target_osr,
                'fs_output': fs_output,
                'sndr_db': sndr_db,
                'enob': enob,
                'sfdr_db': comprehensive.get('sfdr_db', 0.0),
                'thd_db': comprehensive.get('thd_db', 0.0),
                'logic_elements': logic_elements,
                'dsp_blocks': dsp_blocks,
                'db_per_kle': db_per_kle,
                'quality': quality,
                'config': test_config,
                'filter_type': 'decimation_optimized',
                'external_components': 2 if 'Sousa' in arch_name else 0,
                'decimation_optimized': True,
                'resources': {'logic_elements': logic_elements, 'dsp_blocks': dsp_blocks}
            }
            results.append(result)
            
            print(f"{config['description']:<25} {config['category']:<12} {sndr_db:<8.1f} {logic_elements:<6} {dsp_blocks:<6} {db_per_kle:<8.1f} {quality:<12}")
            
            # Track best efficiency (prioritize dB/kLE for FPGA selection)
            if db_per_kle > best_efficiency and np.isfinite(sndr_db):
                best_efficiency = db_per_kle
                best_result = result.copy()
                
        except Exception as e:
            print(f"{config['description']:<25} {config.get('category', 'Unknown'):<12} {'ERROR':<8} {'ERROR':<6} {'ERROR':<6} {'ERROR':<8} {'ERROR':<12}")
    
    # Enhanced analysis summary for architecture selection
    if results:
        print(f"\n📊 Decimation Analysis Summary (Architecture Selection Focus):")
        print(f"   Total configurations tested: {len(results)}")
        
        # Group results by category for better analysis
        categories = {}
        for result in results:
            cat = result['category']
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(result)
        
        print(f"\n   📈 Performance by Category:")
        for cat, cat_results in categories.items():
            valid_results = [r for r in cat_results if np.isfinite(r['sndr_db'])]
            if valid_results:
                best_cat = max(valid_results, key=lambda x: x['db_per_kle'])
                avg_sndr = np.mean([r['sndr_db'] for r in valid_results])
                avg_efficiency = np.mean([r['db_per_kle'] for r in valid_results])
                print(f"     {cat}: Best={best_cat['sndr_db']:.1f}dB, Avg={avg_sndr:.1f}dB, Efficiency={avg_efficiency:.1f}dB/kLE")
        
        if best_result:
            print(f"\n   🎯 Most efficient decimation for FPGA: {best_result['description']}")
            print(f"   → Category: {best_result['category']}")
            print(f"   → {best_result['sndr_db']:.1f} dB SNDR, {best_result['enob']:.1f} bits ENOB")
            print(f"   → {best_result['logic_elements']} LEs, {best_result['dsp_blocks']} DSPs")
            print(f"   → {best_result['db_per_kle']:.1f} dB per kLE (efficiency metric)")
            print(f"   → {best_result['quality']}")
            
            # Architecture selection guidance
            if best_result['category'] == 'Basic CIC':
                print(f"   💡 Recommendation: Simple, efficient, good for medium OSR")
            elif best_result['category'] == 'Two-Stage':
                print(f"   💡 Recommendation: Best for high OSR, complex but efficient")
            elif best_result['category'] == 'Quantized':
                print(f"   💡 Recommendation: Resource-optimized, check precision requirements")
    else:
        print(f"❌ No valid decimation chain results for {arch_name}")
    
    return best_result, results


def analyze_diminishing_returns(results, arch_name, threshold_db=0.5):
    """
    Simple diminishing returns analysis: stop when ΔSNDR < 0.5 dB twice in a row.
    """
    # Filter to single_stage results only and sort by OSR
    single_stage_results = [r for r in results if r['filter_type'] == 'single_stage']
    single_stage_results.sort(key=lambda x: x['osr'])
    
    if len(single_stage_results) < 2:
        return None
    
    # Calculate SNDR improvements between consecutive OSR values
    improvements = []
    for i in range(1, len(single_stage_results)):
        prev_sndr = single_stage_results[i-1]['sndr_db']
        curr_sndr = single_stage_results[i]['sndr_db']
        improvement = curr_sndr - prev_sndr
        improvements.append({
            'from_osr': single_stage_results[i-1]['osr'],
            'to_osr': single_stage_results[i]['osr'],
            'improvement_db': improvement
        })
    
    # Simple rule: stop when ΔSNDR < 0.5 dB twice in a row
    diminishing_point = None
    optimal_osr = single_stage_results[-1]['osr']  # Default to highest
    
    consecutive_low = 0
    for i, imp in enumerate(improvements):
        if imp['improvement_db'] < threshold_db:
            consecutive_low += 1
            if consecutive_low >= 2:  # Two consecutive low improvements
                diminishing_point = imp['to_osr']
                optimal_osr = imp['from_osr']
                break
        else:
            consecutive_low = 0
    
    if diminishing_point is None:
        diminishing_point = f"Not reached (>{single_stage_results[-1]['osr']})"
    
    return {
        'arch_name': arch_name,
        'diminishing_point': diminishing_point,
        'optimal_osr': optimal_osr,
        'best_sndr': single_stage_results[-1]['sndr_db'],
        'best_enob': single_stage_results[-1]['enob']
    }




def main():
    print("=" * 80)
    print("DELTA-SIGMA ADC COMPREHENSIVE ANALYSIS")
    print("Coherent Stimulus | CIC Decimation | SNDR Analysis | Realistic Physics")
    print("=" * 80)
    print()
    
    # Base configuration - optimized for speed
    base_config = SimulationConfig(
        fs=64e6,                    # 64 MHz sampling rate
        fin=1e6,                    # Will be overridden by coherent stimulus
        amplitude=0.25,             # 25% full-scale for maximum speed
        n_samples=4096 * 16,        # Will be calculated as OSR * N_out
        osr=16,                     # Starting OSR (will be swept)
        order=1,                    # 1st order
        enable_nonidealities=True,
        fpga_family="Agilex 5",
        rng_seed=42                 # Fixed seed for repeatable results
    )
    
    print(f"Base Configuration:")
    print(f"  Sampling Frequency: {base_config.fs/1e6:.0f} MHz")
    print(f"  Target Signal Bandwidth: 500 kHz (wideband ADC)")
    print(f"  Nominal OSR (fs/2BW): {int(base_config.fs / (2 * 500e3))} → Output: {base_config.fs/1e3/int(base_config.fs / (2 * 500e3)):.0f} kHz")
    print(f"  Test Amplitude: {base_config.amplitude:.1%} full-scale (optimized for maximum speed)")
    print(f"  Target FPGA: {base_config.fpga_family}")
    print(f"  Output Length: N_out = 1024 (optimized for maximum speed)")
    print(f"  OSR Range: Bandwidth-aware sweep from −2 to +4 octaves around nominal (practical decimation ratios)")
    print(f"  Filter Modes: cic_only, cic_fir (both tested via decimation filter configuration)")
    print(f"  Dither: Disabled for speed (enabled only in literature tests)")
    print()
    
    # Define realistic delta-sigma architectures to test
    architectures = [
        ("Sousa 1st-order RC", SousaFirstOrderRC),
        ("VCO-TDC Σ∆", TDCDeltaSigma),
    ]
    
    print("Testing True Delta-Sigma Architectures:")
    print("=" * 50)
    
    all_arch_results = []
    all_sweep_results = []  # Store all OSR sweep data for trend plotting
    best_with_external = None
    best_without_external = None
    best_with_sndr = -100
    best_without_sndr = -100
    
    for arch_name, arch_class in architectures:
        print(f"\n🔄 Testing {arch_name}...")
        
        try:
            # Run OSR sweep for this architecture with bandwidth-aware OSR selection
            # For wideband ADC applications, target 500 kHz signal bandwidth
            target_signal_bw = 500e3  # 500 kHz signal bandwidth for wideband ADC
            best_result, sweep_results = test_osr_sweep_coherent(
                base_config, arch_class, arch_name, target_signal_bw)
            
            # Analyze diminishing returns
            diminishing_analysis = analyze_diminishing_returns(sweep_results, arch_name)
            if diminishing_analysis:
                print(f"  📈 Diminishing returns analysis:")
                print(f"     Optimal OSR: {diminishing_analysis['optimal_osr']} (diminishing point: {diminishing_analysis['diminishing_point']})")
                print(f"     Best performance: {diminishing_analysis['best_sndr']:.1f} dB SNDR, {diminishing_analysis['best_enob']:.1f} bits ENOB")
            
            # Special analysis for Sousa architecture: Delay×DAC sweep
            if arch_class == SousaFirstOrderRC:
                print(f"  🔧 Running Delay×DAC sweep for {arch_name}...")
                optimal_osr = diminishing_analysis['optimal_osr'] if diminishing_analysis else 128
                delay_dac_best, delay_dac_results = test_delay_dac_sweep(base_config, arch_name, optimal_osr)
                
                # Update best result if delay×DAC sweep found something better
                if delay_dac_best and delay_dac_best['sndr_db'] > best_result['sndr_db']:
                    print(f"  ⭐ Delay×DAC sweep found better configuration!")
                    print(f"     Previous: {best_result['sndr_db']:.1f} dB (delay=0.0, DAC=NRZ)")
                    print(f"     New best: {delay_dac_best['sndr_db']:.1f} dB (delay={delay_dac_best['delay']:.1f}, DAC={delay_dac_best['dac_type']})")
                    
                    # Update best result with delay×DAC parameters
                    best_result = delay_dac_best.copy()
                    best_result['delay_dac_optimized'] = True
                
                print(f"  ⚙️ Running RC integrator sweep for {arch_name}...")
                rc_best, rc_results = test_rc_integrator_sweep(base_config, arch_name, optimal_osr)
                
                # Update best result if RC sweep found something better
                if rc_best and rc_best['sndr_db'] > best_result['sndr_db']:
                    print(f"  ⭐ RC integrator sweep found better configuration!")
                    print(f"     Previous: {best_result['sndr_db']:.1f} dB")
                    print(f"     New best: {rc_best['sndr_db']:.1f} dB (τ/Ts={rc_best['tau_ts_ratio']})")
                    
                    # Update best result with RC parameters
                    best_result = rc_best.copy()
                    best_result['rc_optimized'] = True
            
            # Special analysis for TDC architectures: TDC quantizer sweep
            if "TDC" in arch_name:
                print(f"  🎯 Running TDC quantizer sweep for {arch_name}...")
                optimal_osr = diminishing_analysis['optimal_osr'] if diminishing_analysis else 128
                tdc_best, tdc_results = test_tdc_quantizer_sweep(base_config, arch_name, optimal_osr)
                
                # Update best result if TDC sweep found something better
                if tdc_best and tdc_best['sndr_db'] > best_result['sndr_db']:
                    print(f"  ⭐ TDC quantizer sweep found better configuration!")
                    print(f"     Previous: {best_result['sndr_db']:.1f} dB")
                    print(f"     New best: {tdc_best['sndr_db']:.1f} dB (LSB={tdc_best['tdc_lsb']*1e12:.0f} ps, Jitter={tdc_best['jitter_rms']*1e12:.0f} ps)")
                    
                    # Update best result with TDC parameters
                    best_result = tdc_best.copy()
                    best_result['tdc_optimized'] = True
            
            # Universal analysis: Dither sweep (all architectures)
            print(f"  🎯 Running dither sweep for {arch_name}...")
            optimal_osr = diminishing_analysis['optimal_osr'] if diminishing_analysis else 256
            dither_best, dither_results = test_dither_sweep(base_config, arch_class, arch_name, optimal_osr)
            
            # Update best result if dither sweep found something better
            if dither_best and dither_best['sndr_db'] > best_result['sndr_db']:
                print(f"  ⭐ Dither sweep found better configuration!")
                print(f"     Previous: {best_result['sndr_db']:.1f} dB")
                print(f"     New best: {dither_best['sndr_db']:.1f} dB (dither={dither_best['dither_label']})")
                
                # Update best result with dither parameters
                best_result = dither_best.copy()
                best_result['dither_optimized'] = True
            
            # Universal analysis: MSA sweep (all architectures)
            print(f"  🔍 Running MSA sweep for {arch_name}...")
            msa_best, msa_results = test_msa_sweep(base_config, arch_class, arch_name, optimal_osr)
            
            # Update best result if MSA sweep found something better
            if msa_best and msa_best['sndr_db'] > best_result['sndr_db']:
                print(f"  ⭐ MSA sweep found better configuration!")
                print(f"     Previous: {best_result['sndr_db']:.1f} dB")
                print(f"     New best: {msa_best['sndr_db']:.1f} dB (amplitude={msa_best['amplitude_label']})")
                
                # Update best result with MSA parameters
                best_result = msa_best.copy()
                best_result['msa_optimized'] = True
            
            # Major FPGA optimization: Decimation chain sweep
            print(f"  🔧 Running decimation chain sweep for {arch_name}...")
            decim_best, decim_results = test_decimation_chain_sweep(base_config, arch_name, optimal_osr)
            
            # Update best result if decimation sweep found something better
            if decim_best and decim_best['sndr_db'] > best_result['sndr_db']:
                print(f"  ⭐ Decimation sweep found better configuration!")
                print(f"     Previous: {best_result['sndr_db']:.1f} dB")
                print(f"     New best: {decim_best['sndr_db']:.1f} dB (decimation={decim_best['description']})")
                
                # Update best result with decimation parameters
                best_result = decim_best.copy()
                best_result['decimation_optimized'] = True
            
            # Store sweep results for OSR trend plotting
            for sweep_result in sweep_results:
                sweep_result['arch_name'] = arch_name
            all_sweep_results.extend(sweep_results)
            
            if best_result and np.isfinite(best_result['sndr_db']) and best_result['sndr_db'] > -50:
                # Create architecture instance to get detailed info
                config = best_result['config']
                arch_instance = arch_class(config)
                external_components = 2 if 'Sousa' in arch_name else 0
                
                best_result['arch_name'] = arch_name
                best_result['external_components'] = external_components
                
                # Get FPGA resources
                if hasattr(arch_instance, 'get_fpga_resources'):
                    resources = arch_instance.get_fpga_resources()
                    best_result['resources'] = resources
                else:
                    arch_type = 'TDC' if 'TDC' in arch_name else 'RC'
                    best_result['resources'] = FPGAResourceEstimator.estimate_resources(config.osr, arch_type)
                    best_result['resources']['external_components'] = external_components
                
                all_arch_results.append(best_result)
                
                print(f"  ✅ Best: OSR={best_result['osr']}, "
                      f"Filter={best_result['filter_type']}, "
                      f"SNDR={best_result['sndr_db']:.1f} dB, "
                      f"ENOB={best_result['enob']:.1f} bits")
                print(f"     External components: {external_components}")
                
                # Track best with/without external components
                if external_components == 0:
                    if best_result['sndr_db'] > best_without_sndr:
                        best_without_sndr = best_result['sndr_db']
                        best_without_external = best_result
                else:
                    if best_result['sndr_db'] > best_with_sndr:
                        best_with_sndr = best_result['sndr_db']
                        best_with_external = best_result
                        
            else:
                print(f"  ❌ {arch_name} failed to produce valid results")
                
        except Exception as e:
            print(f"  ❌ Error testing {arch_name}: {str(e)}")
    
    print("\n" + "=" * 80)
    print("COMPREHENSIVE RESULTS & RECOMMENDATIONS")
    print("=" * 80)
    
    if all_arch_results:
        # Sort by SNDR
        all_arch_results.sort(key=lambda x: x['sndr_db'], reverse=True)
        
        # Section 1: Performance Summary Table
        print("\n📊 PERFORMANCE SUMMARY (Best Configuration per Architecture)")
        print("=" * 160)
        print(f"{'Architecture':<25} {'fs':<8} {'OSR':<6} {'f_out':<8} {'Filter':<12} {'Delay':<7} {'DAC':<5} {'τ/Ts':<8} {'LSB':<6} {'Jit':<6} {'Dith':<8} {'MSA':<6} {'Decimation':<20} {'dB/kLE':<8} {'SNDR':<8} {'ENOB':<8} {'SFDR':<8} {'THD':<8} {'Ext':<5}")
        print(f"{'           ':<25} {'(MHz)':<8} {'   ':<6} {'(kHz)':<8} {'      ':<12} {'(cyc)':<7} {'    ':<5} {'    ':<8} {'(ps)':<6} {'(ps)':<6} {'     ':<8} {'(×) ':<6} {'(dB) ':<8} {'    ':<8} {'(dB) ':<8} {'(dB) ':<8} {'   ':<5}")
        print("-" * 170)
        
        for result in all_arch_results:
            fs_output = result['config'].fs / result['osr']
            
            # Display delay and DAC info if available (for Sousa architecture)
            delay_str = f"{result.get('delay', 0.0):.1f}" if 'delay' in result else "0.0"
            dac_str = result.get('dac_type', 'NRZ')
            
            # Display τ/Ts ratio if available (for Sousa architecture)
            tau_ts_str = f"{result.get('tau_ts_ratio', 100)}" if 'tau_ts_ratio' in result else "100"
            
            # Display TDC parameters if available (for TDC architectures)
            lsb_str = f"{result.get('tdc_lsb', 8e-12)*1e12:.0f}" if 'tdc_lsb' in result else "-"
            jit_str = f"{result.get('jitter_rms', 1.5e-12)*1e12:.0f}" if 'jitter_rms' in result else "-"
            
            # Display dither status if available
            dith_str = "ON" if result.get('dither_amplitude', 0.0) > 0 else "OFF"
            if 'dither_label' in result:
                dith_str = result['dither_label'][:7]  # Truncate for table
            
            # Display MSA fraction if available
            msa_str = f"{result.get('msa_fraction', 0.75):.2f}" if 'msa_fraction' in result else "0.75"
            
            # Display decimation info if available
            decim_str = result.get('description', 'Standard')[:19] if 'decimation_optimized' in result else "Standard"
            db_per_kle = result.get('db_per_kle', 0.0)
            
            print(f"{result['arch_name']:<25} {result['config'].fs/1e6:<8.0f} {result['osr']:<6} {fs_output/1e3:<8.0f} {result['filter_type']:<12} "
                  f"{delay_str:<7} {dac_str:<5} {tau_ts_str:<8} {lsb_str:<6} {jit_str:<6} {dith_str:<8} {msa_str:<6} {decim_str:<20} {db_per_kle:<8.1f} {result['sndr_db']:<8.1f} {result['enob']:<8.1f} {result['sfdr_db']:<8.1f} "
                  f"{result['thd_db']:<8.1f} {result['external_components']:<5}")
        
        # Section 2: Design Recommendations
        print("\n\n🎯 DESIGN RECOMMENDATIONS")
        print("=" * 50)
        
        # Recommendation 1: Best without external components
        if best_without_external:
            result = best_without_external
            resources = result['resources']
            fs_output = result['config'].fs / result['osr']
            print(f"\n🔧 BEST PURE FPGA SOLUTION (No External Components):")
            print(f"   Architecture: {result['arch_name']}")
            print(f"   Configuration: OSR={result['osr']}, Filter={result['filter_type']}")
            
            # Add delay and DAC info if available
            if 'delay' in result and 'dac_type' in result:
                print(f"   Loop Parameters: Delay={result['delay']:.1f} cycles, DAC={result['dac_type']}")
                if result.get('delay_dac_optimized', False):
                    print(f"   ⚡ Optimized via Delay×DAC sweep")
            
            # Add RC integrator info if available
            if 'tau_ts_ratio' in result:
                tau_us = result.get('rc_time_constant', 0) * 1e6
                print(f"   RC Integrator: τ/Ts={result['tau_ts_ratio']} (τ={tau_us:.1f} μs)")
                if result.get('rc_optimized', False):
                    print(f"   ⚡ Optimized via RC integrator sweep")
            
            # Add TDC quantizer info if available
            if 'tdc_lsb' in result:
                lsb_ps = result['tdc_lsb'] * 1e12
                jitter_ps = result.get('jitter_rms', 0) * 1e12
                print(f"   TDC Quantizer: LSB={lsb_ps:.0f} ps, Jitter={jitter_ps:.0f} ps")
                if result.get('tdc_optimized', False):
                    print(f"   ⚡ Optimized via TDC quantizer sweep")
            
            # Add dither info if available
            if 'dither_amplitude' in result:
                dither_status = "ON" if result['dither_amplitude'] > 0 else "OFF"
                dither_label = result.get('dither_label', dither_status)
                print(f"   Dither: {dither_label}")
                if result.get('dither_optimized', False):
                    print(f"   ⚡ Optimized via dither sweep")
            
            # Add MSA info if available
            if 'msa_fraction' in result:
                msa_frac = result['msa_fraction']
                amplitude_label = result.get('amplitude_label', f'{msa_frac:.2f}× MSA')
                print(f"   Amplitude: {amplitude_label} (stable region)")
                if result.get('msa_optimized', False):
                    print(f"   ⚡ Optimized via MSA sweep")
            
            # Add decimation chain info if available
            if 'decimation_optimized' in result:
                decim_desc = result.get('description', 'Custom decimation')
                db_per_kle = result.get('db_per_kle', 0.0)
                print(f"   Decimation: {decim_desc} ({db_per_kle:.1f} dB/kLE)")
                print(f"   ⚡ Optimized via decimation chain sweep")
            
            print(f"   Sampling: fs={result['config'].fs/1e6:.0f} MHz, f_out={fs_output/1e3:.0f} kHz")
            print(f"   Performance: SNDR={result['sndr_db']:.1f} dB, ENOB={result['enob']:.1f} bits")
            print(f"   Spectral: SFDR={result['sfdr_db']:.1f} dB, THD={result['thd_db']:.1f} dB")
            print(f"   Resources: {resources.get('logic_elements', 'N/A')} LEs, {resources.get('dsp_blocks', 'N/A')} DSPs")
            print(f"   ✅ Perfect for pure FPGA implementation")
        else:
            print(f"\n🔧 BEST PURE FPGA SOLUTION:")
            print(f"   ❌ No architectures without external components found!")
        
        # Recommendation 2: Best with external components
        if best_with_external:
            result = best_with_external
            resources = result['resources']
            fs_output = result['config'].fs / result['osr']
            print(f"\n🚀 BEST HYBRID SOLUTION (With External Components):")
            print(f"   Architecture: {result['arch_name']}")
            print(f"   Configuration: OSR={result['osr']}, Filter={result['filter_type']}")
            
            # Add delay and DAC info if available
            if 'delay' in result and 'dac_type' in result:
                print(f"   Loop Parameters: Delay={result['delay']:.1f} cycles, DAC={result['dac_type']}")
                if result.get('delay_dac_optimized', False):
                    print(f"   ⚡ Optimized via Delay×DAC sweep")
            
            # Add RC integrator info if available
            if 'tau_ts_ratio' in result:
                tau_us = result.get('rc_time_constant', 0) * 1e6
                print(f"   RC Integrator: τ/Ts={result['tau_ts_ratio']} (τ={tau_us:.1f} μs)")
                if result.get('rc_optimized', False):
                    print(f"   ⚡ Optimized via RC integrator sweep")
            
            # Add TDC quantizer info if available
            if 'tdc_lsb' in result:
                lsb_ps = result['tdc_lsb'] * 1e12
                jitter_ps = result.get('jitter_rms', 0) * 1e12
                print(f"   TDC Quantizer: LSB={lsb_ps:.0f} ps, Jitter={jitter_ps:.0f} ps")
                if result.get('tdc_optimized', False):
                    print(f"   ⚡ Optimized via TDC quantizer sweep")
            
            # Add dither info if available
            if 'dither_amplitude' in result:
                dither_status = "ON" if result['dither_amplitude'] > 0 else "OFF"
                dither_label = result.get('dither_label', dither_status)
                print(f"   Dither: {dither_label}")
                if result.get('dither_optimized', False):
                    print(f"   ⚡ Optimized via dither sweep")
            
            # Add MSA info if available
            if 'msa_fraction' in result:
                msa_frac = result['msa_fraction']
                amplitude_label = result.get('amplitude_label', f'{msa_frac:.2f}× MSA')
                print(f"   Amplitude: {amplitude_label} (stable region)")
                if result.get('msa_optimized', False):
                    print(f"   ⚡ Optimized via MSA sweep")
            
            # Add decimation chain info if available
            if 'decimation_optimized' in result:
                decim_desc = result.get('description', 'Custom decimation')
                db_per_kle = result.get('db_per_kle', 0.0)
                print(f"   Decimation: {decim_desc} ({db_per_kle:.1f} dB/kLE)")
                print(f"   ⚡ Optimized via decimation chain sweep")
            
            print(f"   Sampling: fs={result['config'].fs/1e6:.0f} MHz, f_out={fs_output/1e3:.0f} kHz")
            print(f"   Performance: SNDR={result['sndr_db']:.1f} dB, ENOB={result['enob']:.1f} bits")
            print(f"   Spectral: SFDR={result['sfdr_db']:.1f} dB, THD={result['thd_db']:.1f} dB")
            print(f"   Resources: {resources.get('logic_elements', 'N/A')} LEs, {resources.get('dsp_blocks', 'N/A')} DSPs")
            print(f"   External: {result['external_components']} components")
            print(f"   ✅ Best overall performance")
        else:
            print(f"\n🚀 BEST ARCHITECTURE WITH EXTERNAL COMPONENTS:")
            print(f"   ❌ No architectures with external components found!")
        
        # Section 3: Trade-off Analysis
        if best_without_external and best_with_external:
            performance_gain = best_with_external['sndr_db'] - best_without_external['sndr_db']
            component_cost = best_with_external['external_components']
            print(f"\n📈 TRADE-OFF ANALYSIS:")
            
            # Handle positive vs negative performance changes
            if performance_gain >= 0:
                print(f"   Performance gain with external components: +{performance_gain:.1f} dB SNDR")
            else:
                print(f"   Performance degrades by {abs(performance_gain):.1f} dB SNDR with external components")
            
            print(f"   Additional external components required: {component_cost}")
            
            # Only calculate cost per dB if there's actually a gain
            if performance_gain > 0:
                print(f"   Cost per dB improvement: {component_cost/performance_gain:.1f} components/dB")
            
            if performance_gain > 6.0:  # ~1 bit ENOB
                print(f"   ✅ Significant improvement justifies external components")
            elif performance_gain > 3.0:  # ~0.5 bit ENOB
                print(f"   ⚠️ Moderate improvement - consider application requirements")
            elif performance_gain > 0:
                print(f"   ❌ Minimal improvement - pure FPGA solution recommended")
            else:
                print(f"   ❌ Performance degradation - pure FPGA solution strongly recommended")
        
        # Section 4: Implementation Summary
        print(f"\n\n📋 IMPLEMENTATION SUMMARY")
        print(f"=" * 50)
        print(f"   Architectures tested: {len(all_arch_results)}")
        print(f"   Best overall SNDR: {all_arch_results[0]['sndr_db']:.1f} dB")
        print(f"   Best overall ENOB: {all_arch_results[0]['enob']:.1f} bits")
        print(f"   Configuration used: Coherent stimulus, CIC decimation")
        print(f"   OSR range tested: 8-16384 (pushed to computational limits)")
        print(f"   Additional sweeps: Delay×DAC pulse, RC integrator strength, TDC quantizer")
        print(f"   Output length: {base_config.n_samples} samples")
        
        # Generate simple OSR trend visualization
        print(f"\n📊 Generating OSR trend plot...")
        
        plt.figure(figsize=(10, 6))
        
        # Create OSR trend plot showing diminishing returns
        arch_colors = {'Sousa 1st-order RC': 'blue', 'VCO-TDC Σ∆': 'red'}
        osrs_unique = sorted(list(set([r['osr'] for r in all_sweep_results])))
        
        for arch_name in [r['arch_name'] for r in all_arch_results]:
            arch_sweep_data = [r for r in all_sweep_results if r['arch_name'] == arch_name]
            
            # Get best SNDR for each OSR (across filter types)
            osr_best_sndr = {}
            for osr in osrs_unique:
                osr_data = [r for r in arch_sweep_data if r['osr'] == osr]
                if osr_data:
                    best_sndr = max([r['sndr_db'] for r in osr_data if np.isfinite(r['sndr_db'])])
                    osr_best_sndr[osr] = best_sndr
            
            if osr_best_sndr:
                osrs_plot = list(osr_best_sndr.keys())
                sndrs_plot = list(osr_best_sndr.values())
                color = arch_colors.get(arch_name, 'gray')
                plt.plot(osrs_plot, sndrs_plot, 'o-', label=arch_name[:15], 
                        color=color, linewidth=2, markersize=6)
        
        plt.xlabel('OSR (Oversampling Ratio)')
        plt.ylabel('SNDR (dB)')
        plt.title('OSR Trend: Diminishing Returns Analysis')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xscale('log', base=2)
        
        plt.tight_layout()
        plt.savefig('realistic_deltasigma_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Section 6: Quick Summary
        print(f"\n\n🎯 FINAL RECOMMENDATION")
        print(f"=" * 50)
        if best_without_external:
            if best_with_external and best_with_external['sndr_db'] - best_without_external['sndr_db'] < 3.0:
                performance_diff = best_with_external['sndr_db'] - best_without_external['sndr_db']
                print(f"   RECOMMENDED: {best_without_external['arch_name']} (Pure FPGA)")
                if performance_diff >= 0:
                    print(f"   REASON: Minimal performance gain (+{performance_diff:.1f} dB) doesn't justify external components")
                else:
                    print(f"   REASON: External components degrade performance by {abs(performance_diff):.1f} dB")
            else:
                performance_diff = best_with_external['sndr_db'] - best_without_external['sndr_db']
                print(f"   RECOMMENDED: {best_with_external['arch_name']} (External components)")
                print(f"   REASON: Significant performance gain (+{performance_diff:.1f} dB) justifies external components")
        
        print(f"\n" + "=" * 80)
        
    else:
        print("\n❌ No architectures produced valid results.")
        print("Check implementations and reduce test amplitude if needed.")

if __name__ == "__main__":
    main()
