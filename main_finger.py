"""Fed-XCal fingerprint–finger vein experiment."""

import argparse
import copy
from pathlib import Path
import time
import warnings

import torch

from experiment_utils import Dataset2, set_seed, test0
from loss import ArcFaceLoss, CenterLoss, UncertaintyWeighting
from MetaFuse import SimpleWeightPredictor, test_with_weight_network, train_weight_network
from models.ccnet import ccnet
from XAnchor import communication2, fit_enhanced2


parser = argparse.ArgumentParser(
    description="Fed-XCal | Fingerprint–finger vein"
)

parser.add_argument("--batch_size", type=int, default=512)
parser.add_argument("--epoch_num", type=int, default=3)
parser.add_argument("--com", type=int, default=30)

parser.add_argument("--temp", type=float, default=0.07)
parser.add_argument("--weight1", type=float, default=0.7)
parser.add_argument("--weight2", type=float, default=0.15)
parser.add_argument("--weight3", type=float, default=1.0)
parser.add_argument("--weight4", type=float, default=0.01)
parser.add_argument("--weight5", type=float, default=0.1)
parser.add_argument("--mu", type=float, default=1e-2)
parser.add_argument("--arcface_s", type=float, default=64.0)
parser.add_argument("--arcface_m", type=float, default=0.5)
parser.add_argument("--center_alpha", type=float, default=0.5)
parser.add_argument("--feat_dim", type=int, default=6144)
parser.add_argument("--lr", type=float, default=0.001)

parser.add_argument("--hidden_dim", type=int, default=64)
parser.add_argument("--wn_lr", type=float, default=0.01)
parser.add_argument("--wn_weight_decay", type=float, default=1e-4)
parser.add_argument("--wn_step_size", type=int, default=50)
parser.add_argument("--wn_gamma", type=float, default=0.8)
parser.add_argument("--wn_epochs", type=int, default=500)
parser.add_argument(
    "--metafuse-damage", action="store_true",
    help="train MetaFuse on clean pairs and pairs with Gaussian noise in one modality",
)

parser.add_argument("--id_num", type=int, default=1389)
parser.add_argument("--gpu_id", type=str, default='1')
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--model_save_dir", type=Path)
parser.add_argument("--data-dir", type=Path, help="directory containing the training and test lists")


if __name__ == "__main__":
    args = parser.parse_args()
    results_dir = Path('Results/finger')
    if args.metafuse_damage:
        results_dir /= 'metafuse_damage'
    model_save_dir = args.model_save_dir or (results_dir / 'Saved models')
    warnings.simplefilter('ignore', category=FutureWarning)
    set_seed(args.seed)
    print('Fed-XCal | Fingerprint–finger vein')
    print(time.strftime('%Y-%m-%d_%H-%M-%S'))

    names = ('FV-USM', 'ST', 'HKPU', 'SR', 'SV', 'SP')
    data_dir = args.data_dir or Path('Data/fingerprint-finger vein')
    train_set_files = [data_dir / f'client_{idx}_train.txt' for idx in range(6)]
    test_set_files = [data_dir / f'client_{idx}_test.txt' for idx in range(6)]
    missing = [str(path) for path in train_set_files + test_set_files if not path.is_file()]
    if missing:
        parser.error('Missing dataset lists: ' + ', '.join(missing) + '. Run genText.py --finger or pass --data-dir.')

    for files in (train_set_files, test_set_files):
        for first, second in zip(files[::2], files[1::2]):
            left, right = [
                [int(line.rsplit(maxsplit=1)[1]) for line in path.read_text(encoding='utf-8').splitlines()]
                for path in (first, second)
            ]
            if not left or left != right or min(left) < 0 or max(left) >= args.id_num:
                parser.error(f'Expected aligned identity labels in {first} and {second}')

    train_datas = Dataset2(train_set_files, args.batch_size)
    server_model = ccnet(num_classes=args.id_num).cuda()
    prox_server_model1 = copy.deepcopy(server_model)
    prox_server_model2 = copy.deepcopy(server_model)
    weight_predictor = SimpleWeightPredictor(input_dim=args.id_num, hidden_dim=args.hidden_dim)
    weight_predictors = [copy.deepcopy(weight_predictor) for _ in range(3)]
    models = [copy.deepcopy(server_model) for _ in range(6)]

    arcface_criterion = ArcFaceLoss(num_classes=args.id_num, feat_dim=args.feat_dim,
                                   s=args.arcface_s, m=args.arcface_m).cuda()
    center_criterion = CenterLoss(num_classes=args.id_num, feat_dim=args.feat_dim, alpha=args.center_alpha).cuda()
    client_loss_weightings = [UncertaintyWeighting(num_tasks=6).cuda() for _ in models]
    optimizers = [torch.optim.Adam([
        {'params': model.parameters(), 'lr': args.lr},
        {'params': weighting.parameters(), 'lr': args.lr}
    ]) for model, weighting in zip(models, client_loss_weightings)]

    client_weights = [1 / 3] * 3
    loss_names = ('CE', 'SupCon (intra-modal)', 'FedProx', 'ArcFace', 'Center', 'CMRA (cross-modal)')

    for com in range(args.com):
        for idx, model in enumerate(models):
            if idx % 2 == 0:
                current_global_model, paired_global_model = prox_server_model1, prox_server_model2
            else:
                current_global_model, paired_global_model = prox_server_model2, prox_server_model1
            for epoch in range(args.epoch_num):
                for phase in ('training', 'testing'):
                    fit_enhanced2(
                        0, epoch, model, train_datas[idx],
                        optimize=optimizers[idx],
                        phase=phase,
                        use_simplified=False,
                        global_model=current_global_model,
                        paired_global_model=paired_global_model,
                        current_com=com + 1,
                        total_com=args.com,
                        client_mu=args.mu,
                        args=args,
                        arcface_criterion=arcface_criterion,
                        center_criterion=center_criterion,
                        uncertainty_weighting=client_loss_weightings[idx]
                    )

        model1s = [models[0], models[2], models[4]]
        model2s = [models[1], models[3], models[5]]
        prox_server_model1, _ = communication2(0, 0, 'fedmylove', prox_server_model1, model1s, client_weights)
        prox_server_model2, _ = communication2(0, 0, 'fedmylove', prox_server_model2, model2s,
                                              client_weights)

        if (com + 1) % 10 == 0:
            for name, weighting in zip(names, client_loss_weightings):
                current_weights = weighting.get_current_weights()
                status = ', '.join(f'{loss}: {weight:.4f}' for loss, weight in zip(loss_names, current_weights))
                print(f'Com {com + 1} | {name} (1/σ²) - {status}')

    model_save_dir.mkdir(parents=True, exist_ok=True)
    for idx, model in enumerate(models):
        model_path = model_save_dir / f'model_client_{idx}.pth'
        torch.save(model.state_dict(), model_path)
        print(f'Model {idx} ({names[idx]}) saved to {model_path}')
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad = False

    for pair in range(3):
        first, second = 2 * pair, 2 * pair + 1
        pair_dir = results_dir / f'{names[first]}-{names[second]}'
        weight_predictors[pair] = train_weight_network(
            model1=models[first],
            model2=models[second],
            weight_network=weight_predictors[pair],
            gallery_file1=train_set_files[first],
            gallery_file2=train_set_files[second],
            args=args,
            batch_size=512,
            checkpoint_path=pair_dir / "best_weight_network.pth",
        )

    for pair in range(3):
        first, second = 2 * pair, 2 * pair + 1
        pair_dir = results_dir / f'{names[first]}-{names[second]}'
        test_with_weight_network(
            model1=models[first],
            model2=models[second],
            weight_network=weight_predictors[pair],
            gallery_file1=train_set_files[first],
            gallery_file2=train_set_files[second],
            query_file1=test_set_files[first],
            query_file2=test_set_files[second],
            path_rst=str(pair_dir),
            roc_save_dir=str(pair_dir),
            test_name='fedper_weight_network_0'
        )

    for idx, name in enumerate(names):
        test0(models[idx], train_set_files[idx], test_set_files[idx],
              roc_save_dir=str(results_dir / name), test_name=name)
