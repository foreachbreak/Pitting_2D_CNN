import shutil
from pathlib import Path
from datetime import datetime

src_dirs = ['models', 'visualizations', 'results', 'logs']
root_dir = Path('D:/rmworkkkk/ms_dianshi/code/Pitting2/2D_CNN')
runs_dir = root_dir / 'runs'

# 创建初始运行目录
run_name = f'initial_run_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
current_run_dir = runs_dir / run_name
current_run_dir.mkdir(parents=True, exist_ok=True)

# 移动现有文件
for src in src_dirs:
    src_path = root_dir / src
    if src_path.exists():
        dst_path = current_run_dir / src
        if dst_path.exists():
            shutil.rmtree(dst_path)
        shutil.move(str(src_path), str(dst_path))
        print(f'Moved {src} -> {current_run_dir}/{src}')

# 创建 summary
with open(current_run_dir / 'summary.txt', 'w', encoding='utf-8') as f:
    f.write(f'运行名称: {run_name}\n')
    f.write(f'时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
    f.write(f'准确率: 99.02%\n')
    f.write(f'备注: 初始运行\n')

print(f'\nDone! 初始运行已保存到: {current_run_dir}')
