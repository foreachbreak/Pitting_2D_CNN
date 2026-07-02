"""
正确解析MCC5-THU文件名结构
处理health和miss_teeth没有严重程度的情况
"""
import re

def parse_filename(fname):
    pattern_with_severity = r'^([a-z_]+)_(L|M|H)_(speed_circulation|torque_circulation)_(.+)\.csv$'
    pattern_without_severity = r'^([a-z_]+)_(speed_circulation|torque_circulation)_(.+)\.csv$'
    
    match = re.match(pattern_with_severity, fname)
    if match:
        fault_type = match.group(1)
        severity = match.group(2)
        mode = match.group(3)
        condition = match.group(4)
    else:
        match = re.match(pattern_without_severity, fname)
        if match:
            fault_type = match.group(1)
            severity = 'N/A'
            mode = match.group(2)
            condition = match.group(3)
        else:
            return None
    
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

def analyze_files():
    test_files = [
        'health_speed_circulation_10Nm-1000rpm.csv',
        'miss_teeth_speed_circulation_20Nm-3000rpm.csv',
        'gear_pitting_L_speed_circulation_10Nm-1000rpm.csv',
        'gear_wear_M_torque_circulation_2000rpm_20Nm.csv',
        'teeth_break_H_torque_circulation_1000rpm_10Nm.csv',
        'teeth_crack_L_speed_circulation_10Nm-2000rpm.csv',
        'teeth_break_and_bearing_inner_M_torque_circulation_3000rpm_20Nm.csv',
    ]
    
    print("="*70)
    print("MCC5-THU File Name Structure Analysis")
    print("="*70)
    
    for fname in test_files:
        parsed = parse_filename(fname)
        if parsed:
            print("")
            print("File: " + fname)
            print("  Fault Type: " + parsed['fault_type'])
            print("  Severity: " + parsed['severity'])
            print("  Mode: " + parsed['mode'])
            print("  Target Load: " + str(parsed['load']) + " Nm")
            print("  Target RPM: " + str(parsed['rpm']) + " rpm")
        else:
            print("")
            print("Cannot parse: " + fname)
    
    print("")
    print("="*70)
    print("File Name Formats:")
    print("="*70)
    print("With Severity: {fault_type}_{L/M/H}_{mode}_{condition}.csv")
    print("Without Severity: {fault_type}_{mode}_{condition}.csv")
    print("")
    print("Mode Differences:")
    print("  speed_circulation:  {load}Nm-{rpm}rpm")
    print("  torque_circulation: {rpm}rpm_{load}Nm")

if __name__ == "__main__":
    analyze_files()
