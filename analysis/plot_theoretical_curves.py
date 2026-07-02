"""
绘制论文中的理论设定曲线：
1. 时变转速-时间曲线
2. 时变负载-时间曲线
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path

matplotlib.use('Agg')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

def plot_speed_time_curve():
    t = np.linspace(0, 60, 600)
    speed = np.zeros_like(t)

    for i, time in enumerate(t):
        if 0 <= time < 10:
            speed[i] = 1000 * (time / 10)
        elif 10 <= time < 20:
            speed[i] = 1000
        elif 20 <= time < 25:
            speed[i] = 1000 - 500 * ((time - 20) / 5)
        elif 25 <= time < 35:
            speed[i] = 500
        elif 35 <= time < 40:
            speed[i] = 500 + 500 * ((time - 35) / 5)
        elif 40 <= time < 50:
            speed[i] = 1000
        elif 50 <= time <= 60:
            speed[i] = 1000 - 1000 * ((time - 50) / 10)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t, speed, 'b-', linewidth=2)
    
    ax.axhline(y=1000, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax.axhline(y=500, color='red', linestyle='--', linewidth=1, alpha=0.5)
    
    ax.text(55, 1020, '1000/2000/3000', color='red', fontsize=10)
    ax.text(55, 520, '500/1500/2500', color='red', fontsize=10)
    
    for time in [10, 20, 25, 35, 40, 50]:
        ax.axvline(x=time, color='orange', linestyle=':', linewidth=1, alpha=0.5)
        ax.text(time, -50, str(time), ha='center', fontsize=9)
    
    ax.set_title('The set time-varying speed-time curve', fontsize=14, fontweight='bold')
    ax.set_xlabel('Time/s', fontsize=12)
    ax.set_ylabel('Speed/rpm', fontsize=12)
    ax.set_xlim([0, 65])
    ax.set_ylim([-100, 1100])
    ax.grid(True, alpha=0.3)
    
    return fig

def plot_load_time_curve():
    t = np.linspace(0, 60, 600)
    torque = np.zeros_like(t)

    for i, time in enumerate(t):
        if 0 <= time < 10:
            torque[i] = 10 * (time / 10)
        elif 10 <= time < 20:
            torque[i] = 10
        elif 20 <= time < 25:
            torque[i] = 10 - 5 * ((time - 20) / 5)
        elif 25 <= time < 35:
            torque[i] = 5
        elif 35 <= time < 40:
            torque[i] = 5 + 5 * ((time - 35) / 5)
        elif 40 <= time < 50:
            torque[i] = 10
        elif 50 <= time <= 60:
            torque[i] = 10 - 10 * ((time - 50) / 10)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t, torque, 'b-', linewidth=2)
    
    ax.axhline(y=10, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax.axhline(y=5, color='red', linestyle='--', linewidth=1, alpha=0.5)
    
    ax.text(55, 10.5, '10/20', color='red', fontsize=10)
    ax.text(55, 5.5, '5/15', color='red', fontsize=10)
    
    for time in [10, 20, 25, 35, 40, 50]:
        ax.axvline(x=time, color='orange', linestyle=':', linewidth=1, alpha=0.5)
        ax.text(time, -1, str(time), ha='center', fontsize=9)
    
    ax.set_title('The set time-varying load-time curve', fontsize=14, fontweight='bold')
    ax.set_xlabel('Time/s', fontsize=12)
    ax.set_ylabel('Torque/Nm', fontsize=12)
    ax.set_xlim([0, 65])
    ax.set_ylim([-2, 12])
    ax.grid(True, alpha=0.3)
    
    return fig

def main():
    output_dir = Path(r"D:\rmworkkkk\ms_dianshi\code\Pitting2\results\full_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)

    fig1 = plot_speed_time_curve()
    save_path1 = output_dir / 'set_speed_time_curve.png'
    fig1.savefig(save_path1, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig1)
    print(f"Saved: {save_path1.name}")

    fig2 = plot_load_time_curve()
    save_path2 = output_dir / 'set_load_time_curve.png'
    fig2.savefig(save_path2, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig2)
    print(f"Saved: {save_path2.name}")

    print("\nDone!")

if __name__ == "__main__":
    main()
