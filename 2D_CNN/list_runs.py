"""
查看所有运行记录
"""
from pathlib import Path
import config

def list_runs():
    cfg = config.Config()
    runs_dir = cfg.RUNS_DIR
    
    if not runs_dir.exists():
        print("没有找到 runs 目录")
        return
    
    run_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()], reverse=True)
    
    if not run_dirs:
        print("没有找到任何运行记录")
        return
    
    print(f"{'='*100}")
    print(f"{'运行名称':<40} {'时间':<20} {'准确率':<10} {'备注'}")
    print(f"{'='*100}")
    
    for run_dir in run_dirs:
        summary_file = run_dir / 'summary.txt'
        if summary_file.exists():
            with open(summary_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            info = {}
            for line in lines:
                line = line.strip()
                if line and ':' in line:
                    key, val = line.split(':', 1)
                    info[key.strip()] = val.strip()
            
            name = run_dir.name
            time = info.get('时间', '-')
            acc = info.get('准确率', '-')
            note = info.get('备注', '-')
            
            print(f"{name:<40} {time:<20} {acc:<10} {note}")
    
    print(f"{'='*100}")
    print(f"\n共 {len(run_dirs)} 次运行")

if __name__ == "__main__":
    list_runs()
