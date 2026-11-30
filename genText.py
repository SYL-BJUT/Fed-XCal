import argparse
from pathlib import Path
import random


PALM_LISTS = (
    ('BlUE.txt', 'train_MSBLUE .txt', 'test_MSBLUE.txt'),
    ('NIR.txt', 'train_MSNIR .txt', 'test_MSNIR.txt'),
    ('WHT.txt', 'train_WHT.txt', 'test_WHT.txt'),
    ('700.txt', 'train_700.txt', 'test_700.txt'),
    ('TP.txt', 'Tongji_print_train.txt', 'Tongji_print_test.txt'),
    ('TV.txt', 'Tongji_vein_train.txt', 'Tongji_vein_test.txt'),
)
FINGER_LISTS = (
    'FV-USM.txt', 'SOCOFing-Thumb.txt',
    'HKPU.txt', 'SOCOFing-ring.txt',
    'samples_fv.txt', 'samples_fp.txt',
)
TRAIN_COUNT = 3
PALM_TEST_COUNT = 3


def read_samples(path):
    samples = []
    with path.open(encoding='utf-8-sig') as file:
        for line_number, line in enumerate(file, 1):
            line = line.strip()
            if not line:
                continue
            try:
                _, label = line.rsplit(maxsplit=1)
                samples.append((int(label), line + '\n'))
            except ValueError as error:
                raise ValueError(f'{path}:{line_number}: expected an image path and integer label') from error
    if not samples:
        raise ValueError(f'{path}: no samples found')
    return samples


def split_by_label(samples, source, *, finger, rng):
    by_label = {}
    for label, line in samples:
        by_label.setdefault(label, []).append(line)

    train, test = [], []
    minimum = TRAIN_COUNT if finger else TRAIN_COUNT + PALM_TEST_COUNT
    for label, images in by_label.items():
        if len(images) < minimum:
            raise ValueError(f'{source}: identity {label} has {len(images)} images, expected at least {minimum}')
        if finger:
            train.extend(images[:TRAIN_COUNT])
            test.extend(images[TRAIN_COUNT:])
        else:
            rng.shuffle(images)
            train.extend(images[:TRAIN_COUNT])
            test.extend(images[TRAIN_COUNT:minimum])
    return train, test


def main():
    parser = argparse.ArgumentParser(description='Generate Fed-XCal training and test lists.')
    parser.add_argument('--finger', action='store_true', help='generate fingerprint and finger-vein lists')
    args = parser.parse_args()
    data_dir = Path('Data')
    if args.finger:
        data_dir /= 'fingerprint-finger vein'
        configs = [
            (source, f'client_{index}_train.txt', f'client_{index}_test.txt')
            for index, source in enumerate(FINGER_LISTS)
        ]
    else:
        configs = PALM_LISTS

    rng = random.Random(42)
    sources = [data_dir / source for source, _, _ in configs]
    try:
        samples = [read_samples(source) for source in sources]
        if args.finger:
            for index in range(0, len(samples), 2):
                left = [label for label, _ in samples[index]]
                right = [label for label, _ in samples[index + 1]]
                if left != right:
                    raise ValueError(f'Expected aligned finger labels in {sources[index]} and {sources[index + 1]}')
        splits = [split_by_label(rows, source, finger=args.finger, rng=rng) for rows, source in zip(samples, sources)]
    except (OSError, ValueError) as error:
        parser.error(str(error))

    for (source, train_name, test_name), (train, test) in zip(configs, splits):
        train_file = data_dir / train_name
        test_file = data_dir / test_name
        train_file.write_text(''.join(train), encoding='utf-8')
        test_file.write_text(''.join(test), encoding='utf-8')
        print(source)
        print(f'   训练集: {train_file} ({len(train)}行)')
        print(f'   测试集: {test_file} ({len(test)}行)')


if __name__ == '__main__':
    main()
