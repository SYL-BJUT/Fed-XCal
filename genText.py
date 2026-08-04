import os
import random

random.seed(42)


def split_by_label(input_file, output_prefix):
    # 读取所有行
    with open(input_file, 'r') as f:
        lines = f.readlines()


    label_dict = {}
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 2:
            label = int(parts[1])
            if label not in label_dict:
                label_dict[label] = []
            label_dict[label].append(line)


    train_lines = []
    test_lines = []

    for label, items in label_dict.items():
        random.shuffle(items)
        train_lines.extend(items[:3])
        test_lines.extend(items[3:6])


    train_file = output_prefix + '_train.txt'
    test_file = output_prefix + '_test.txt'

    with open(train_file, 'w') as f:
        f.writelines(train_lines)

    with open(test_file, 'w') as f:
        f.writelines(test_lines)

    print(f"✅ {input_file}")
    print(f"   训练集: {train_file} ({len(train_lines)}行)")
    print(f"   测试集: {test_file} ({len(test_lines)}行)")
    print()



configs = [
    (r".\Data\BlUE.txt", r".\Data\train_MSBLUE"),
    (r".\Data\NIR.txt", r".\Data\train_MSNIR"),
    (r".\Data\WHT.txt", r".\Data\train_WHT"),
    (r".\Data\700.txt", r".\Data\train_700"),
    (r".\Data\TP.txt", r".\Data\Tongji_print"),
    (r".\Data\TV.txt", r".\Data\Tongji_vein"),
]

for input_file, output_prefix in configs:
    if os.path.exists(input_file):
        split_by_label(input_file, output_prefix)
    else:
        print(f"❌ 文件不存在: {input_file}")