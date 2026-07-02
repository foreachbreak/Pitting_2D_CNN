"""
完整分析MCC5-THU数据集文件名结构
"""
import re
from collections import defaultdict

def parse_filename(fname):
    pattern = r'^([a-z_]+?)_(L|M|H)?_(speed_circulation|torque_circulation)_(.+)\.csv$'
    match = re.match(pattern, fname)
    
    if match:
        fault_type = match.group(1)
        severity = match.group(2) or 'N/A'
        mode = match.group(3)
        condition = match.group(4)
        
        if mode == 'speed_circulation':
            load_match = re.search(r'(\d+)Nm', condition)
            rpm_match = re.search(r'(\d+)rpm', condition)
            load = int(load_match.group(1)) if load_match else None
            rpm = int(rpm_match.group(1)) if rpm_match else None
        else:
            load_match = re.search(r'(\d+)Nm', condition)
            rpm_match = re.search(r'(\d+)rpm', condition)
            load = int(load_match.group(1)) if load_match else None
            rpm = int(rpm_match.group(1)) if rpm_match else None
        
        return {
            'fault_type': fault_type,
            'severity': severity,
            'mode': mode,
            'load': load,
            'rpm': rpm,
            'condition': condition
        }
    return None

def analyze_files():
    files = [
        'health_speed_circulation_10Nm-1000rpm.csv',
        'gear_pitting_L_speed_circulation_10Nm-1000rpm.csv',
        'gear_wear_M_torque_circulation_2000rpm_20Nm.csv',
        'miss_teeth_speed_circulation_20Nm-3000rpm.csv',
        'teeth_break_H_torque_circulation_1000rpm_10Nm.csv',
        'teeth_crack_L_speed_circulation_10Nm-2000rpm.csv',
        'teeth_break_and_bearing_inner_M_torque_circulation_3000rpm_20Nm.csv',
    ]
    
    print("="*70)
    print("MCC5-THU 文件名结构解析")
    print("="*70)
    
    for fname in files:
        parsed = parse_filename(fname)
        if parsed:
            print(f"\n文件: {fname}")
            print(f"  故障类型: {parsed['fault_type']}")
            print(f"  严重程度: {parsed['severity']}")
            print(f"  工况模式: {parsed['mode']}")
            print(f"  目标负载: {parsed['load']} Nm")
            print(f"  目标转速: {parsed['rpm']} rpm")
            print(f"  条件格式: {parsed['condition']}")
    
    print("\n" + "="*70)
    print("文件名格式总结:")
    print("="*70)
    print("speed_circulation 格式: {fault_type}_{severity}_speed_circulation_{load}Nm-{rpm}rpm.csv")
    print("torque_circulation 格式: {fault_type}_{severity}_torque_circulation_{rpm}rpm_{load}Nm.csv")
    print("\n故障类型列表:")
    print("  health (健康), gear_pitting (点蚀), gear_wear (磨损)")
    print("  miss_teeth (断齿), teeth_break (断裂), teeth_crack (裂纹)")
    print("  teeth_break_and_bearing_inner (断齿+轴承内圈)")
    print("  teeth_break_and_bearing_outer (断齿+轴承外圈)")
    print("\n严重程度: L(轻度), M(中度), H(重度)")
    print("  * health和miss_teeth无严重程度")

if __name__ == "__main__":
    analyze_files()
