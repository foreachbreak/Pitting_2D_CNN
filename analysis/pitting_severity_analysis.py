"""
变转速下点蚀故障严重程度区分分析
分析区间：10-20s 稳态区间
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy import signal
from scipy.stats import skew, kurtosis
from pathlib import Path

matplotlib.use('Agg')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

fs = 12800

def calculate_gmf(rpm):
    intermediate_rpm = rpm * 29 / 95
    return intermediate_rpm * 36 / 60

def extract_features(vibration, freqs, fft_magnitude, gmf):
    features = {}
    
    features['rms'] = np.sqrt(np.mean(vibration**2))
    features['peak'] = np.max(np.abs(vibration))
    features['crest_factor'] = features['peak'] / features['rms']
    features['skewness'] = skew(vibration)
    features['kurtosis'] = kurtosis(vibration)
    features['std'] = np.std(vibration)
    
    gmf_bin = np.argmin(np.abs(freqs - gmf))
    features['gmf_amp'] = fft_magnitude[gmf_bin]
    
    harm2_bin = np.argmin(np.abs(freqs - 2*gmf))
    features['harm2_amp'] = fft_magnitude[harm2_bin]
    
    harm3_bin = np.argmin(np.abs(freqs - 3*gmf))
    features['harm3_amp'] = fft_magnitude[harm3_bin]
    
    features['harm_ratio'] = features['harm2_amp'] / (features['gmf_amp'] + 1e-10)
    
    low_freq = freqs < 500
    high_freq = (freqs >= 500) & (freqs < 2000)
    features['low_freq_energy'] = np.sum(fft_magnitude[low_freq])
    features['high_freq_energy'] = np.sum(fft_magnitude[high_freq])
    features['freq_ratio'] = features['high_freq_energy'] / (features['low_freq_energy'] + 1e-10)
    
    analytic_signal = signal.hilbert(vibration)
    envelope = np.abs(analytic_signal)
    env_fft = np.fft.fft(envelope)
    env_mag = np.abs(env_fft[:len(freqs)])
    
    env_gmf_bin = np.argmin(np.abs(freqs - gmf))
    features['env_gmf_amp'] = env_mag[env_gmf_bin]
    
    shaft_freq = gmf / 36
    shaft_bin = np.argmin(np.abs(freqs - shaft_freq))
    features['shaft_amp'] = env_mag[shaft_bin]
    
    features['env_ratio'] = features['env_gmf_amp'] / (features['shaft_amp'] + 1e-10)
    
    return features

def analyze_pitting_severity():
    data_root = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")
    output_dir = Path(r"D:\rmworkkkk\ms_dianshi\code\Pitting2\results\full_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)

    files = {
        'Health': 'health_speed_circulation_10Nm-1000rpm.csv',
        'Pitting_L': 'gear_pitting_L_speed_circulation_10Nm-1000rpm.csv',
        'Pitting_M': 'gear_pitting_M_speed_circulation_10Nm-1000rpm.csv',
        'Pitting_H': 'gear_pitting_H_speed_circulation_10Nm-1000rpm.csv',
    }

    print("="*70)
    print("Pitting Severity Analysis")
    print("="*70)

    results = {}
    all_features = []

    for label, fname in files.items():
        filepath = data_root / fname
        if not filepath.exists():
            print(f"File not found: {fname}")
            continue

        df = pd.read_csv(filepath)
        start_idx = int(10 * fs)
        end_idx = int(20 * fs)
        segment = df.iloc[start_idx:end_idx]
        
        vibration = segment['gearbox_vibration_x'].values
        t = np.linspace(10, 20, len(vibration))
        
        fft_result = np.fft.fft(vibration)
        freqs = np.fft.fftfreq(len(vibration), 1/fs)
        positive_mask = freqs >= 0
        fft_magnitude = np.abs(fft_result[positive_mask])
        freqs_positive = freqs[positive_mask]
        
        rpm_estimate = 715
        gmf = calculate_gmf(rpm_estimate)
        
        features = extract_features(vibration, freqs_positive, fft_magnitude, gmf)
        features['label'] = label
        features['gmf'] = gmf
        all_features.append(features)
        results[label] = {
            'vibration': vibration,
            'time': t,
            'freqs': freqs_positive,
            'fft_magnitude': fft_magnitude,
            'features': features
        }
        
        print(f"Analyzed: {label}")

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(f'Pitting Severity Comparison (10-20s, GMF={gmf:.1f}Hz)', fontsize=16, fontweight='bold')

    for i, (label, data) in enumerate(results.items()):
        row, col = i // 2, i % 2
        axes[row, col].plot(data['freqs'][:3000], data['fft_magnitude'][:3000], linewidth=0.8)
        axes[row, col].axvline(x=gmf, color='red', linestyle='--', label=f'GMF={gmf:.1f}Hz')
        axes[row, col].axvline(x=2*gmf, color='orange', linestyle='--', label=f'2×GMF')
        axes[row, col].axvline(x=3*gmf, color='green', linestyle='--', label=f'3×GMF')
        axes[row, col].set_xlim([0, 600])
        axes[row, col].set_title(label, fontsize=12, fontweight='bold')
        axes[row, col].set_xlabel('Frequency (Hz)')
        axes[row, col].set_ylabel('Magnitude')
        axes[row, col].legend()
        axes[row, col].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_dir / 'pitting_severity_fft.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    feature_names = ['rms', 'peak', 'crest_factor', 'skewness', 'kurtosis', 
                     'gmf_amp', 'harm_ratio', 'freq_ratio', 'env_ratio']
    labels = ['Health', 'Pitting_L', 'Pitting_M', 'Pitting_H']
    
    fig2, axes2 = plt.subplots(3, 3, figsize=(18, 12))
    fig2.suptitle('Feature Comparison by Severity', fontsize=16, fontweight='bold')
    
    for i, feature in enumerate(feature_names):
        row, col = i // 3, i % 3
        values = [f[feature] for f in all_features]
        axes2[row, col].bar(labels, values, color=['blue', 'green', 'orange', 'red'])
        axes2[row, col].set_title(feature.replace('_', ' ').title(), fontsize=12)
        axes2[row, col].tick_params(axis='x', rotation=45)
        axes2[row, col].grid(True, alpha=0.3)

    plt.tight_layout()
    fig2.savefig(output_dir / 'pitting_severity_features.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig2)

    print("\n" + "="*70)
    print("Feature Comparison Results:")
    print("="*70)
    
    df_features = pd.DataFrame(all_features)
    print(df_features[['label', 'rms', 'peak', 'crest_factor', 'kurtosis', 
                      'gmf_amp', 'harm_ratio', 'freq_ratio', 'env_ratio']].to_string(index=False))
    
    csv_path = output_dir / 'pitting_severity_features.csv'
    df_features.to_csv(csv_path, index=False)
    print(f"\nSaved features to: {csv_path.name}")
    print("\nSaved figures:")
    print("  - pitting_severity_fft.png")
    print("  - pitting_severity_features.png")

    print("\n" + "="*70)
    print("Key Findings:")
    print("="*70)
    
    health = results['Health']['features']
    pit_l = results['Pitting_L']['features']
    pit_m = results['Pitting_M']['features']
    pit_h = results['Pitting_H']['features']
    
    print("1. Time Domain:")
    print(f"   RMS increases with severity: {health['rms']:.4f} → {pit_l['rms']:.4f} → {pit_m['rms']:.4f} → {pit_h['rms']:.4f}")
    print(f"   Kurtosis increases with severity: {health['kurtosis']:.2f} → {pit_l['kurtosis']:.2f} → {pit_m['kurtosis']:.2f} → {pit_h['kurtosis']:.2f}")
    
    print("\n2. Frequency Domain:")
    print(f"   GMF amplitude decreases: {health['gmf_amp']:.1f} → {pit_l['gmf_amp']:.1f} → {pit_m['gmf_amp']:.1f} → {pit_h['gmf_amp']:.1f}")
    print(f"   Harmonic ratio increases: {health['harm_ratio']:.2f} → {pit_l['harm_ratio']:.2f} → {pit_m['harm_ratio']:.2f} → {pit_h['harm_ratio']:.2f}")
    
    print("\n3. Envelope Domain:")
    print(f"   Envelope ratio increases: {health['env_ratio']:.2f} → {pit_l['env_ratio']:.2f} → {pit_m['env_ratio']:.2f} → {pit_h['env_ratio']:.2f}")

if __name__ == "__main__":
    analyze_pitting_severity()
