import argparse
import copy
import datetime
import gc
import json
import math
import multiprocessing
import os
import pickle
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import cv2 as cv
import h5py
import numpy as np
import psutil
import scipy
import scipy.io as io
from PIL import Image
from referencing.typing import Anchor
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn import metrics
from sklearn.metrics import auc, roc_curve
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
plt.switch_backend('agg')
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import torch.optim as optim
from torch.nn import DataParallel
from torch.optim import lr_scheduler
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import models, transforms
from utils import *
from utils.util import (
    plotLossACC, saveFeatureMaps, saveGaborFilters,
    saveLossACC, saveParameters
)
from models import MyDataset, NormSingleROI
from models.dataset import MyDataset2
from models.ccnet import ccnet as co3net
from loss import (
    ArcFaceLoss, CenterLoss, SimplifiedSupConLoss,
    SupConLoss, UncertaintyWeighting
)
from MetaFuse import (
    SimpleWeightPredictor, calculate_ideal_weights, test_with_weight_network, train_weight_network
)
from XAnchor import fit_enhanced1
parser = argparse.ArgumentParser(
    description="Fed-XCal"
)

parser.add_argument("--batch_size", type=int, default=512)
parser.add_argument("--epoch_num", type=int, default=3)
parser.add_argument("--com", type=int, default=100)

parser.add_argument("--temp", type=float, default=0.07)
parser.add_argument("--weight1", type=float, default=0.8)
parser.add_argument("--weight2", type=float, default=0.2)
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

parser.add_argument("--id_num", type=int, default=1300)
parser.add_argument("--gpu_id", type=int, help="CUDA device index when --device is cuda")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--model_save_dir", type=Path)
METHODS = {
    0: "pfedla",
    2: "fedfv",
    3: "dpfed_palm",
    4: "without_fl",
    5: "fedavg",
    6: "fedprox",
    7: "fedper",
    8: "psfed_palm",
    9: "fedpalm",
}
parser.add_argument("--run-id", "--run_id", type=int, choices=tuple(METHODS),
                    help="; ".join(f"{index}: {name}" for index, name in METHODS.items())
                    + ". Omit to run all methods in order.")
parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "Data",
                    help="Directory containing the palmprint and palm-vein train and test lists")
parser.add_argument("--output-dir", type=Path, default=Path("Results"))
parser.add_argument("--redstep", type=int, default=30)
parser.add_argument("--num-workers", type=int, default=2)
parser.add_argument("--device", default="cuda", help="PyTorch device, such as cuda:0 or cpu")

import warnings

warnings.simplefilter('ignore', category=FutureWarning)

def set_seed(seed):
    """for reproducibility
    :param seed:
    :return:
    """
    np.random.seed(seed)
    random.seed(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
# Testing for single-modal
def save_roc_data_and_plot(scores, labels, save_dir, test_name):

    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve, auc
        import json


        os.makedirs(save_dir, exist_ok=True)


        binary_labels = np.array([(1 if label == 1 else 0) for label in labels])


        similarity_scores = 1 - np.array(scores)


        fpr, tpr, thresholds = roc_curve(binary_labels, similarity_scores)
        roc_auc = auc(fpr, tpr)


        roc_data = {
            'scores': scores.tolist() if isinstance(scores, np.ndarray) else list(scores),
            'labels': labels.tolist() if isinstance(labels, np.ndarray) else list(labels),
            'binary_labels': binary_labels.tolist(),
            'similarity_scores': similarity_scores.tolist(),
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'thresholds': thresholds.tolist(),
            'auc': roc_auc,
            'test_name': test_name
        }


        json_file = os.path.join(save_dir, 'roc_data.json')
        with open(json_file, 'w') as f:
            json.dump(roc_data, f, indent=2)


        txt_file = os.path.join(save_dir, 'roc_data.txt')
        with open(txt_file, 'w') as f:
            f.write(f"# ROC Data for {test_name}\n")
            f.write(f"# AUC: {roc_auc:.6f}\n")
            f.write("# Format: FPR TPR Threshold\n")
            for i in range(len(fpr)):
                f.write(f"{fpr[i]:.6f} {tpr[i]:.6f} {thresholds[i]:.6f}\n")


        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                 label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
                 label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {test_name}')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)


        img_file = os.path.join(save_dir, 'roc_curve.png')
        plt.savefig(img_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"ROC saved to {save_dir} (AUC: {roc_auc:.6f})")

        return roc_auc

    except Exception as e:
        print(f"保存ROC数据时出错: {e}")
        return None
def test0(model, gallery_file, query_file, path_rst):
    global avgeer, avgacc

    print('Start Testing!')

    ### Calculate EER

    path_hard = os.path.join(path_rst, 'rank1_hard')

    trainset = MyDataset(txt=gallery_file, transforms=None, train=True)
    testset = MyDataset(txt=query_file, transforms=None, train=False)

    batch_size = 512

    data_loader_train = DataLoader(dataset=trainset, batch_size=batch_size, num_workers=args.num_workers)
    data_loader_test = DataLoader(dataset=testset, batch_size=batch_size, num_workers=args.num_workers)

    # output dir
    if not os.path.exists(path_rst):
        os.makedirs(path_rst)

    if not os.path.exists(path_hard):
        os.makedirs(path_hard)

    net = model

    device = next(net.parameters()).device
    net.eval()

    # feature extraction:

    featDB_train = []
    iddb_train = []

    for batch_id, (datas, target) in enumerate(data_loader_train):

        data = datas[0]

        data = data.to(device)
        target = target.to(device)

        codes = net.getFeatureCode(data)
        codes = codes.cpu().detach().numpy()
        y = target.cpu().detach().numpy()

        if batch_id == 0:
            featDB_train = codes
            iddb_train = y
        else:
            featDB_train = np.concatenate((featDB_train, codes), axis=0)
            iddb_train = np.concatenate((iddb_train, y))

    featDB_test = []
    iddb_test = []

    for batch_id, (datas, target) in enumerate(data_loader_test):

        data = datas[0]
        data = data.to(device)
        target = target.to(device)

        codes = net.getFeatureCode(data)

        codes = codes.cpu().detach().numpy()
        y = target.cpu().detach().numpy()

        if batch_id == 0:
            featDB_test = codes
            iddb_test = y
        else:
            featDB_test = np.concatenate((featDB_test, codes), axis=0)
            iddb_test = np.concatenate((iddb_test, y))

    # verification EER of the test set
    s = []  # matching score
    l = []  # intra-class or inter-class matching
    ntest = featDB_test.shape[0]
    ntrain = featDB_train.shape[0]

    for i in range(ntest):
        feat1 = featDB_test[i]

        for j in range(ntrain):
            feat2 = featDB_train[j]

            cosdis = np.dot(feat1, feat2)
            dis = np.arccos(np.clip(cosdis, -1, 1)) / np.pi

            s.append(dis)

            if iddb_test[i] == iddb_train[j]:
                l.append(1)
            else:
                l.append(-1)

    if not os.path.exists(path_rst + 'veriEER'):
        os.makedirs(path_rst + 'veriEER')
    if not os.path.exists(path_rst + 'veriEER/rank1_hard/'):
        os.makedirs(path_rst + 'veriEER/rank1_hard/')
    with open(path_rst + 'veriEER/scores_VeriEER.txt', 'w') as f:
        for i in range(len(s)):
            score = str(s[i])
            label = str(l[i])
            f.write(score + ' ' + label + '\n')

    sys.stdout.flush()

    def getGI(pathScore, surname):
        pathIn = os.path.dirname(pathScore)

        pathOut = os.path.join(pathIn, surname)
        if os.path.exists(pathOut) == False:
            os.makedirs(pathOut)

        # 从.txt文件加载分数 第一列是分数，第二列是标签（1为genuine，-1为impostor）
        scores = np.loadtxt(pathScore)
        if scores.size == 0 or scores.ndim == 1:
            print(f"Warning: {pathScore} is empty or contains unexpected data.")
        else:
            inscore = scores[scores[:, 1] == 1, 0]
        inscore = scores[scores[:, 1] == 1, 0]
        outscore = scores[scores[:, 1] == -1, 0]
        maxvin = np.max(inscore)
        minvin = np.min(inscore)
        maxvo = np.max(outscore)
        minvo = np.min(outscore)

        meanvin = np.mean(inscore)
        stdvin = np.std(inscore)

        meanvo = np.mean(outscore)
        stdvo = np.std(outscore)

        samples = 100

        # 将两组分数归一化到0到samples的范围内
        inscore = (inscore - minvin) * (samples / (maxvin - minvin) if maxvin > minvin else 0)
        outscore = (outscore - minvo) * (samples / (maxvo - minvo) if maxvo > minvo else 0)

        histin = np.zeros((samples + 1, 1), dtype='int32')
        histo = np.zeros((samples + 1, 1), dtype='int32')

        histin = histin[:, 0]
        histo = histo[:, 0]

        for i in inscore:
            i = int(round(i))
            histin[i] += 1
        for i in outscore:
            i = int(round(i))
            histo[i] += 1
        histin = np.array(histin)
        histo = np.array(histo)

        sumtmp = np.sum(histin)
        histin = histin / sumtmp * 100

        sumtmp = np.sum(histo)
        histo = histo / sumtmp * 100
        plt.figure(1)
        plt.plot(np.linspace(0, 1, samples + 1) * (maxvo - minvo) + minvo, histo, 'r', label='Impostor')
        plt.plot(np.linspace(0, 1, samples + 1) * (maxvin - minvin) + minvin, histin, 'b', label='Genuine')
        plt.legend(loc='upper right', fontsize=13)
        plt.xlabel('Matching Score', fontsize=13)
        plt.ylabel('Percentage (%)', fontsize=13)
        plt.ylim([0, 1.2 * np.max([histin.max(), histo.max()])])
        plt.grid(True)
        plt.savefig(os.path.join(pathOut, 'GI_curve.png'))
        plt.close()

        with open(os.path.join(pathOut, 'matching_score_distr.txt'), 'w') as f:
            f.writelines('[min, max] [mean +- std]\n')
            f.writelines('inner: [%.10f, %.10f] [%.10f +- %.10f]\n' % (minvin, maxvin, meanvin, stdvin))
            f.writelines('outer: [%.10f, %.10f] [%.10f +- %.10f]\n' % (minvo, maxvo, meanvo, stdvo))
            f.writelines('number of genuine matching:  %d\n' % inscore.shape)
            f.writelines('number of impostor matching: %d\n' % outscore.shape)

        xin = np.linspace(0, 1, samples + 1) * (maxvin - minvin) + minvin
        xo = np.linspace(0, 1, samples + 1) * (maxvo - minvo) + minvo

        with open(os.path.join(pathOut, 'matching_hist.txt'), 'w') as f:
            for i in range(samples + 1):
                f.writelines('%.4f %.4f %.4f %.4f\n' % (xin[i], histin[i], xo[i], histo[i]))

    pathScore = path_rst + 'veriEER/scores_VeriEER.txt'
    surname = 'scores_VeriEER'
    getGI(pathScore, surname)

    def getEER(pathScore, surname):
        global avgeer, avgacc
        pathIn = os.path.dirname(pathScore)
        pathOut = os.path.join(pathIn, surname)
        if os.path.exists(pathOut) == False:
            os.makedirs(pathOut)

        scores = np.loadtxt(pathScore)

        inscore = scores[scores[:, 1] == 1, 0]
        outscore = scores[scores[:, 1] == -1, 0]

        start = time.time()

        mIn = inscore.mean()
        mOut = outscore.mean()
        if mIn < mOut:
            inscore = -inscore
            outscore = -outscore

        y = np.vstack((np.ones((len(inscore), 1)), np.zeros((len(outscore), 1))))
        scores = np.vstack((inscore.reshape(-1, 1), outscore.reshape(-1, 1)))

        fpr, tpr, thresholds = metrics.roc_curve(y, scores, pos_label=1)
        roc_auc = auc(fpr, tpr)

        eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
        thresh = interp1d(fpr, thresholds)(eer)

        if mIn < mOut:
            thresh = -thresh
            thresholds = -thresholds

        print('eer: %.6f%% th: %.3f auc: %.10f' % (eer * 100, thresh, roc_auc))
        avgeer += eer
        diffV = np.abs(fpr - (1 - tpr))
        idx = np.argmin(diffV)
        eer_1_2 = (fpr[idx] + (1 - tpr[idx])) / 2.0
        th_1_2 = thresholds[idx]
        print('eer_1/2: %.6f%% th_1/2: %.3f auc: %.10f' % (eer_1_2 * 100, th_1_2, roc_auc))

        with open(os.path.join(pathOut, 'rst_eer_th_auc.txt'), 'w') as f:
            f.writelines('%.10f %.4f %.10f\n' % (eer, thresh, roc_auc))
            f.writelines('%.10f %.4f %.10f\n' % (eer_1_2, th_1_2, -1))

        with open(os.path.join(pathOut, 'DET_th_far_frr.txt'), 'w') as f:
            fnr = 1 - tpr
            for i in range(len(fpr)):
                f.writelines('%.6f\t%.10f\t%.10f\n' % (thresholds[i], fpr[i], fnr[i]))

        pdf = PdfPages(os.path.join(pathOut, 'roc_det.pdf'))
        fpr = fpr * 100
        tpr = tpr * 100
        fnr = fnr * 100

        plt.figure()
        plt.plot(fpr, tpr, color='b', linestyle='-', marker='^', label='ROC curve')
        plt.plot(np.linspace(0, 100, 101), np.linspace(100, 0, 101), 'k-', label='EER')

        plt.xlim([0, 5])
        plt.ylim([90, 100])

        plt.legend(loc='best')
        plt.grid(True)
        plt.title('ROC curve')
        plt.xlabel('FAR (%)')
        plt.ylabel('GAR (%)')
        plt.savefig(os.path.join(pathOut, 'ROC.png'))

        pdf.savefig()
        plt.close()

        plt.figure()
        plt.plot(fpr, fnr, color='b', linestyle='-', marker='^', label='DET curve')
        plt.plot(np.linspace(0, 100, 101), np.linspace(0, 100, 101), 'k-', label='EER')

        plt.xlim([0, 5])
        plt.ylim([0, 5])

        plt.legend(loc='best')
        plt.grid(True)
        plt.title('DET curve')
        plt.xlabel('FAR (%)')
        plt.ylabel('FRR (%)')
        plt.savefig(os.path.join(pathOut, 'DET.png'))

        pdf.savefig()
        plt.close()

        plt.figure()
        plt.plot(thresholds, fpr, color='r', linestyle='-', marker='.', label='FAR')
        plt.plot(thresholds, fnr, color='b', linestyle='-', marker='^', label='FRR')

        plt.legend(loc='best')
        plt.grid(True)
        plt.title('FAR and FRR Curves')
        plt.xlabel('Thresholds')
        plt.ylabel('FAR, FRR (%)')
        plt.savefig(os.path.join(pathOut, 'FAR_FRR.png'))

        pdf.savefig()
        plt.close()
        pdf.close()

    getEER(pathScore, surname)

    save_roc_data_and_plot(s, l, path_rst, Path(path_rst).name)

    def calculate_rank1_accuracy(iddb_test, iddb_train, s, ntest, ntrain):
        global avgacc
        cnt = 0
        corr = 0
        for i in range(ntest):
            probeID = iddb_test[i]

            dis = np.zeros((ntrain, 1))

            for j in range(ntrain):
                dis[j] = s[cnt]
                cnt += 1

            idx = np.argmin(dis[:])

            galleryID = iddb_train[idx]

            if probeID == galleryID:
                corr += 1
        rankacc = corr / ntest * 100
        avgacc = avgacc + rankacc
        print('rank-1 acc: %.3f%%' % rankacc)

    calculate_rank1_accuracy(iddb_test, iddb_train, s, ntest, ntrain)


def paired_loaders(train, batch_size, workers):
    loaders = []
    for first, second in zip(train[::2], train[1::2]):
        for primary, auxiliary in ((first, second), (second, first)):
            dataset = MyDataset2(txt=primary, txt_auxiliary=auxiliary, train=True, imside=128, outchannels=1)
            loaders.append(DataLoader(dataset, batch_size=batch_size, num_workers=workers, shuffle=True))
    return loaders


# Train
def fit(run_id, epoch, model, data_loader, optimize=None, phase='training', k=1):

    if phase not in ['training', 'testing']:
        raise TypeError('Invalid phase input!')

    model.train() if phase == 'training' else model.eval()
    device = next(model.parameters()).device


    running_loss = 0
    entro_loss = 0
    supcon_loss = 0
    arcFace_Loss = 0
    Triplet_loss = 0
    running_correct = 0


    prev_weights = {name: param.clone().detach().requires_grad_(True) for name, param in model.named_parameters()}

    for batch_id, (datas, target) in enumerate(data_loader):
        data = datas[0].to(device)
        data_con = datas[1].to(device)
        target = target.to(device)

        if phase == 'training':
            optimize.zero_grad()
            output, fe1 = model(data, target)

            _, fe2 = model(data_con, target)
            fe = torch.cat([fe1.unsqueeze(1), fe2.unsqueeze(1)], dim=1)
        else:
            with torch.no_grad():
                output, fe1 = model(data, None)
                _, fe2 = model(data_con, None)
                fe = torch.cat([fe1.unsqueeze(1), fe2.unsqueeze(1)], dim=1)


        ce = criterion(output, target)
        ce2 = con_criterion(fe, target)

        loss = weight1 * ce + weight2 * ce2

        loss = loss.mean()


        running_loss += loss.data.cpu().numpy()
        entro_loss += ce.data.cpu().numpy()
        supcon_loss += ce2.data.cpu().numpy()


        preds = output.data.max(dim=1, keepdim=True)[1]
        running_correct += preds.eq(target.data.view_as(preds)).cpu().sum().numpy()

        # 反向传播和优化
        if phase == 'training':
            loss.backward()
            optimize.step()


    current_weights = {name: param for name, param in model.named_parameters()}


    delta_theta = {key: current_weights[key] - prev_weights[key] for key in current_weights.keys()}


    total = len(data_loader.dataset)
    loss = running_loss / total
    entroloss = entro_loss / total
    supconloss = supcon_loss / total
    arcFaceLoss = arcFace_Loss / total
    Tripletloss = Triplet_loss / total
    accuracy = (100.0 * running_correct) / total


    if epoch % 1 == 0 and phase == 'testing' and k == 1:
        print(
            f'Epoch {epoch}: \t{phase} loss is \t{loss:.5f}, Entropy_loss is \t{entroloss:.5f}, SupCon_loss is \t{supconloss:.5f}, arcFace_Loss is \t{arcFaceLoss:.5f}, Triplet_loss is \t{Tripletloss:.5f}; Accuracy is \t{running_correct}/{total} \t{accuracy:.3f}%')

    return loss, accuracy, delta_theta
#Aggregation
def communication2(n, m, mode, server_model, models, client_weights):
    with torch.no_grad():
        if mode.lower() == 'fedprox':
            mu = 0.01
            for key in server_model.state_dict().keys():
                if 'bn' not in key:
                    temp = torch.zeros_like(server_model.state_dict()[key], dtype=torch.float32)
                    for client_idx in range(len(client_weights)):
                        temp += client_weights[client_idx] * models[client_idx].state_dict()[key]
                    server_model.state_dict()[key].data.copy_(temp)
                    for client_idx in range(len(client_weights)):
                        models[client_idx].state_dict()[key].data.copy_(server_model.state_dict()[key] - mu * (
                                server_model.state_dict()[key] - models[client_idx].state_dict()[key]))
        if mode.lower() == 'fedfv':


            for key in server_model.state_dict().keys():



                if 'num_batches_tracked' in key:
                    server_model.state_dict()[key].data.copy_(models[0].state_dict()[key])

                    continue



                is_classification_layer = any(pattern in key for pattern in ['fc1', 'arclayer_', 'drop'])

                if is_classification_layer:

                    continue

                else:



                    temp = torch.zeros_like(server_model.state_dict()[key], dtype=torch.float32)

                    for client_idx in range(len(client_weights)):
                        temp += client_weights[client_idx] * models[client_idx].state_dict()[key]

                    server_model.state_dict()[key].data.copy_(temp)



            m = 0.5

            for client_idx in range(len(client_weights)):

                for key in server_model.state_dict().keys():



                    if 'num_batches_tracked' in key:
                        continue



                    is_classification_layer = any(pattern in key for pattern in ['fc1', 'arclayer_', 'drop'])

                    if is_classification_layer:
                        continue



                    new_param = (1 - m) * server_model.state_dict()[key] + m * models[client_idx].state_dict()[key]

                    models[client_idx].state_dict()[key].data.copy_(new_param)
        if mode.lower() == 'fedper':

            for key in server_model.state_dict().keys():

                if 'num_batches_tracked' in key:
                    server_model.state_dict()[key].data.copy_(models[0].state_dict()[key])
                    continue


                is_classification_layer = any(pattern in key for pattern in ['fc1', 'arclayer_', 'drop'])

                if is_classification_layer:

                    continue
                else:

                    temp = torch.zeros_like(server_model.state_dict()[key], dtype=torch.float32)
                    for client_idx in range(len(client_weights)):
                        temp += client_weights[client_idx] * models[client_idx].state_dict()[key]
                    server_model.state_dict()[key].data.copy_(temp)


                    for client_idx in range(len(client_weights)):
                        models[client_idx].state_dict()[key].data.copy_(server_model.state_dict()[key])
        elif mode.lower() == 'fedavg':
            for key in server_model.state_dict().keys():

                if 'num_batches_tracked' in key:
                    server_model.state_dict()[key].data.copy_(models[0].state_dict()[key])
                else:
                    temp = torch.zeros_like(server_model.state_dict()[key])
                    for client_idx in range(len(client_weights)):
                        temp += client_weights[client_idx] * models[client_idx].state_dict()[key]
                    server_model.state_dict()[key].data.copy_(temp)
                    for client_idx in range(len(client_weights)):
                        models[client_idx].state_dict()[key].data.copy_(server_model.state_dict()[key])
    return server_model, models


MODALITIES = ("BLUE", "NIR", "WHT", "700", "Tongji_print", "Tongji_vein")
PAIR_NAMES = ("BLUE-NIR", "WHT-700", "Tongji_print-Tongji_vein")
TRAIN_NAMES = (
    "train_MSBLUE .txt", "train_MSNIR .txt", "train_WHT.txt", "train_700.txt",
    "Tongji_print_train.txt", "Tongji_vein_train.txt",
)
TEST_NAMES = (
    "test_MSBLUE.txt", "test_MSNIR.txt", "test_WHT.txt", "test_700.txt",
    "Tongji_print_test.txt", "Tongji_vein_test.txt",
)
FUSION_BATCH_SIZE = 512


def _read_list(path):
    paths, labels = [], []
    with path.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, 1):
            try:
                image, label = line.strip().rsplit(maxsplit=1)
                labels.append(int(label))
            except ValueError as error:
                raise ValueError(f"{path}:{number}: expected an image path and integer label") from error
            paths.append(image)
    if not labels:
        raise ValueError(f"Empty data list: {path}")
    return paths, labels


def _lists(directory, classes):
    directory = Path(directory)
    train = [directory / f"client_{index}_train.txt" for index in range(6)]
    query = [directory / f"client_{index}_test.txt" for index in range(6)]
    numbered = train + query
    if not any(path.exists() for path in numbered):
        train = [directory / name for name in TRAIN_NAMES]
        query = [directory / name for name in TEST_NAMES]
        for index, name in enumerate(("MSBLUE", "MSNIR", *MODALITIES[2:])):
            for paths, split in ((train, "train"), (query, "test")):
                generated = directory / f"{name}_{split}.txt"
                if not paths[index].is_file() and generated.is_file():
                    paths[index] = generated
    missing = [str(path) for path in train + query if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing palm data lists: " + ", ".join(missing))
    for first, second in zip((train + query)[::2], (train + query)[1::2]):
        _, left = _read_list(first)
        _, right = _read_list(second)
        if min(left + right) < 0 or max(left + right) >= classes:
            raise ValueError(f"Labels must be in [0, {classes - 1}]: {first}, {second}")
        if left != right:
            raise ValueError(f"Unaligned modality identities: {first}, {second}")
    return train, query


def _loader(path, batch_size, workers, *, augment, shuffle=False, fedpalm=False):
    if fedpalm:
        images, labels = _read_list(path)
        dataset = FedPalmDataset(images, labels, train=augment)
    else:
        dataset = PSFedPalmDataset(txt=path, train=augment, imside=128, outchannels=1)
    return DataLoader(dataset, batch_size=batch_size, num_workers=workers, shuffle=shuffle)


class PSFedPalmDataset(MyDataset):
    def _read_txt_file(self):
        self.images_path, self.images_label = _read_list(Path(self.text_path))


class FedPalmDataset(torch.utils.data.Dataset):

    def __init__(self, image_paths, labels, transforms=None, train=True, imside=128, outchannels=1):
        self.train = train
        self.imside = imside
        self.chs = outchannels
        self.transforms = transforms
        if transforms is None:
            operations = [torchvision.transforms.Resize(self.imside)]
            if train:
                operations.append(torchvision.transforms.RandomChoice([
                    torchvision.transforms.ColorJitter(brightness=0, contrast=0.05, saturation=0, hue=0),
                    torchvision.transforms.RandomResizedCrop(size=self.imside, scale=(0.8, 1.0), ratio=(1.0, 1.0)),
                    torchvision.transforms.RandomPerspective(distortion_scale=0.15, p=1),
                    torchvision.transforms.RandomChoice([
                        torchvision.transforms.RandomRotation(degrees=10, interpolation=Image.BICUBIC, expand=False,
                                         center=(0.5 * self.imside, 0.0)),
                        torchvision.transforms.RandomRotation(degrees=10, interpolation=Image.BICUBIC, expand=False,
                                         center=(0.0, 0.5 * self.imside)),
                    ]),
                ]))
            operations.extend([torchvision.transforms.ToTensor(), NormSingleROI(outchannels=self.chs)])
            self.transforms = torchvision.transforms.Compose(operations)
        self.images_path = image_paths
        self.images_label = labels

    def __getitem__(self, index):
        img_path = self.images_path[index]
        label = self.images_label[index]
        idx2 = np.random.choice(np.arange(len(self.images_label))[np.array(self.images_label) == label])
        if self.train == True:
            idx2 = np.random.choice(np.arange(len(self.images_label))[np.array(self.images_label) == label])
        img_path2 = self.images_path[idx2]
        try:
            data = Image.open(img_path).convert('L')
            data = self.transforms(data)
            data2 = Image.open(img_path2).convert('L')
            data2 = self.transforms(data2)
        except Exception as e:
            print(f'    [Dataset] 加载图片失败: {img_path}')
            print(f'    [Dataset] 错误信息: {e}')
            raise
        data = [data, data2]
        return (data, int(label))

    def __len__(self):
        return len(self.images_path)


class FedPalmCCNet(co3net):
    def __init__(self, num_classes):
        super().__init__(num_classes)
        self.alpha_raw = nn.Parameter(torch.tensor(0.0))
        self.beta_raw = nn.Parameter(torch.tensor(0.0))

    @property
    def alpha(self):
        return F.softmax(torch.stack([self.alpha_raw, self.beta_raw]), dim=0)[0]

    @property
    def beta(self):
        return F.softmax(torch.stack([self.alpha_raw, self.beta_raw]), dim=0)[1]

    def forward(self, x, y=None):
        x1, x2, x3 = self.cb1(x), self.cb2(x), self.cb3(x)
        x_cat = torch.cat((x1, x2, x3), dim=1)
        x_flat = x_cat.view(x_cat.size(0), -1)
        feat_4096 = self.fc(x_flat)
        feat_2048 = self.fc1(feat_4096)
        features = torch.cat((feat_4096, feat_2048), dim=1)
        logits = self.arclayer_(self.drop(feat_2048), y)
        return logits, F.normalize(features, dim=-1), x_flat


@torch.no_grad()
def _aggregate(server, clients, *, broadcast, average_counters):
    weights = [1 / len(clients)] * len(clients)
    server_state = server.state_dict()
    client_states = [client.state_dict() for client in clients]
    for key, value in server_state.items():
        if not average_counters and "num_batches_tracked" in key:
            value.copy_(client_states[0][key])
            continue
        aggregate = torch.zeros_like(value, dtype=torch.float32) if average_counters else torch.zeros_like(value)
        for weight, state in zip(weights, client_states):
            aggregate += weight * state[key]
        value.copy_(aggregate)
        if broadcast:
            for state in client_states:
                state[key].copy_(value)


def _fit_psfed_client(epoch, model, data_loader, server_model, aux_model, criterion, con_criterion,
                       args, device, optimize, phase):
    if phase == 'training':
        model.train()
        aux_model.train()
        server_model.train()
    if phase == 'testing':
        model.eval()
        aux_model.eval()
        server_model.eval()
    running_loss = 0
    entro_loss = 0
    supcon_loss = 0
    prox_loss = 0
    mse_loss = 0
    running_correct = 0
    cri_mse = nn.MSELoss().to(device)
    for (batch_id, (datas, target)) in enumerate(data_loader):
        data = datas[0]
        data = data.to(device)
        data_con = datas[1]
        data_con = data_con.to(device)
        target = target.to(device)
        if phase == 'training':
            optimize.zero_grad()
            (output, fe1) = model(data, target)
            (_, fe2) = model(data_con, target)
            (_, fe3) = aux_model(data, target)
            fe = torch.cat([fe1.unsqueeze(1), fe2.unsqueeze(1)], dim=1)
        else:
            with torch.no_grad():
                (output, fe1) = model(data, None)
                (_, fe2) = model(data_con, None)
                (_, fe3) = aux_model(data, None)
                fe = torch.cat([fe1.unsqueeze(1), fe2.unsqueeze(1)], dim=1)
        ce = criterion(output, target)
        ce2 = con_criterion(fe, target)
        ce3 = cri_mse(fe1, fe3.detach())
        w_diff = torch.tensor(0.0).to(device)
        for (w, w_t) in zip(server_model.parameters(), model.parameters()):
            w_diff += torch.pow(torch.norm(w - w_t) + 1e-09, 2)
        w_diff = torch.sqrt(w_diff)
        loss2 = args.mu / 2.0 * w_diff
        w_diff = torch.tensor(0.0).to(device)
        for (w, w_t) in zip(aux_model.parameters(), model.parameters()):
            w_diff += torch.pow(torch.norm(w - w_t) + 1e-09, 2)
        w_diff = torch.sqrt(w_diff)
        loss3 = args.mu / 2.0 * w_diff
        loss2 = loss2 + loss3
        loss = args.weight1 * ce + args.weight2 * ce2 + args.weight3 * ce3 + loss2
        running_loss += loss.data.cpu().numpy()
        entro_loss += ce.data.cpu().numpy()
        supcon_loss += ce2.data.cpu().numpy()
        prox_loss += loss2.data.cpu().numpy() * args.weight3
        mse_loss += ce3.data.cpu().numpy()
        preds = output.data.max(dim=1, keepdim=True)[1]
        running_correct += preds.eq(target.data.view_as(preds)).cpu().sum().numpy()
        if phase == 'training':
            loss.backward(retain_graph=None)
            optimize.step()
    total = len(data_loader.dataset)
    loss = running_loss / total
    entroloss = entro_loss / total
    supconloss = supcon_loss / total
    proxloss = prox_loss / total
    mseloss = mse_loss * args.weight3 / total
    accuracy = 100.0 * running_correct / total
    if phase == "testing":
        print(f"Epoch {epoch}: loss={loss:.5f}, CE={entroloss:.5f}, SupCon={supconloss:.5f}, "
              f"Prox={proxloss:.5f}, MSE={mseloss:.5f}, ACC={accuracy:.3f}%")
    return loss, accuracy


def _fedpalm_similarity(fe_origi, fes):
    fe = fe_origi
    fe_origi = fe_origi.unsqueeze(0)
    similarities = torch.einsum('nbi, mbi -> nb', fes, fe_origi)
    similarities_t = similarities.T
    n_other = fes.shape[0]
    top_indices = torch.topk(similarities_t, n_other, dim=-1).indices
    batch_indices = torch.arange(fes.shape[1]).unsqueeze(1)
    if n_other == 2:
        fe1 = fes[top_indices[:, 0], batch_indices[:, 0], :]
        fe2 = fes[top_indices[:, 1], batch_indices[:, 0], :]
        fe_back = 0.9 * fe + 0.05 * fe1 + 0.05 * fe2
    elif n_other >= 3:
        fe1 = fes[top_indices[:, 0], batch_indices[:, 0], :]
        fe2 = fes[top_indices[:, 1], batch_indices[:, 0], :]
        fe3 = fes[top_indices[:, 2], batch_indices[:, 0], :]
        fe_back = 0.8 * fe + 0.1 * fe1 + 0.1 * fe2
    else:
        fe_back = fe
    return fe_back


def _fit_fedpalm_stage1(epoch, model, models, anchor_model, data_loader, now_id, *,
                        criterion, con_criterion, weight1, weight2, device,
                        anch_optimize=None, optimize=None, phase='training'):
    if phase != 'training' and phase != 'testing':
        raise TypeError('phase must be "training" or "testing"')
    if phase == 'training':
        model.train()
        anchor_model.train()
        for idx in range(len(models)):
            models[idx].train()
        for param in model.parameters():
            param.requires_grad = True
        for param in anchor_model.parameters():
            param.requires_grad = True
        for idx in range(len(models)):
            for param in models[idx].parameters():
                param.requires_grad = True
    else:
        model.eval()
        anchor_model.eval()
        for idx in range(len(models)):
            models[idx].eval()
    running_loss = 0
    running_correct = 0
    ce_anchor_loss = 0
    for (batch_id, (datas, target)) in enumerate(data_loader):
        data = datas[0]
        data = data.to(device)
        data_con = datas[1]
        data_con = data_con.to(device)
        target = target.to(device)
        if phase == 'training':
            (output, fe_origi, _) = model(data, target)
            (output2, fe_origi2, _) = model(data_con, target)
            (anch_output, ancho_fe, _) = anchor_model(data, target)
            (anch_output2, ancho_fe2, _) = anchor_model(data_con, target)
            local_fe = fe_origi
            local_fe2 = fe_origi2
            anchor_fe = ancho_fe
            anchor_fe2 = ancho_fe2
            ce_local = criterion(output, target)
            local_fe_pair = torch.cat([local_fe.unsqueeze(1), local_fe2.unsqueeze(1)], dim=1)
            ce_local_contrast = con_criterion(local_fe_pair, target)
            loss_local = weight1 * ce_local + weight2 * ce_local_contrast
            ce_anchor = criterion(anch_output, target)
            anchor_fe_pair = torch.cat([anchor_fe.unsqueeze(1), anchor_fe2.unsqueeze(1)], dim=1)
            ce_anchor_contrast = con_criterion(anchor_fe_pair, target)
            loss_anchor = weight1 * ce_anchor + weight2 * ce_anchor_contrast
            loss = loss_local + loss_anchor
            optimize.zero_grad()
            anch_optimize.zero_grad()
            loss.backward()
            optimize.step()
            anch_optimize.step()
        else:
            with torch.no_grad():
                (output, fe_origi, _) = model(data, None)
                (output2, fe_origi2, _) = model(data_con, None)
                (anch_output, ancho_fe, _) = anchor_model(data, None)
                (anch_output2, ancho_fe2, _) = anchor_model(data_con, None)
                local_fe = fe_origi
                local_fe2 = fe_origi2
                anchor_fe = ancho_fe
                anchor_fe2 = ancho_fe2
                ce_local = criterion(output, target)
                local_fe_pair = torch.cat([local_fe.unsqueeze(1), local_fe2.unsqueeze(1)], dim=1)
                ce_local_contrast = con_criterion(local_fe_pair, target)
                loss_local = weight1 * ce_local + weight2 * ce_local_contrast
                ce_anchor = criterion(anch_output, target)
                anchor_fe_pair = torch.cat([anchor_fe.unsqueeze(1), anchor_fe2.unsqueeze(1)], dim=1)
                ce_anchor_contrast = con_criterion(anchor_fe_pair, target)
                loss_anchor = weight1 * ce_anchor + weight2 * ce_anchor_contrast
                loss = loss_local + loss_anchor
        running_loss += loss.data.cpu().numpy()
        ce_anchor_loss += ce_anchor.data.cpu().numpy()
        preds = output.data.max(dim=1, keepdim=True)[1]
        running_correct += preds.eq(target.data.view_as(preds)).cpu().sum().numpy()
    total = len(data_loader.dataset)
    loss = running_loss / total
    an_loss = ce_anchor_loss / total
    accuracy = 100.0 * running_correct / total
    if epoch % 1 == 0:
        print(f"Epoch {epoch} [stage 1]: loss={loss:.5f}, anchor loss={an_loss:.5f}, ACC={accuracy:.3f}%")
    return (loss, accuracy)


def _fit_fedpalm_stage2(epoch, model, models, anchor_model, data_loader, now_id, *,
                        criterion, con_criterion, weight1, weight2, device,
                        anch_optimize=None, optimize=None, phase='training'):
    if phase != 'training' and phase != 'testing':
        raise TypeError('phase must be "training" or "testing"')
    if phase == 'training':
        model.train()
        anchor_model.train()
        for idx in range(len(models)):
            models[idx].train()
        for (name, param) in model.named_parameters():
            if any((layer in name for layer in ['cb1.', 'cb2.', 'cb3.', 'fc.', 'fc1.'])):
                param.requires_grad = False
            else:
                param.requires_grad = True
        for param in anchor_model.parameters():
            param.requires_grad = True
        for idx in range(len(models)):
            for (name, param) in models[idx].named_parameters():
                if any((layer in name for layer in ['cb1.', 'cb2.', 'cb3.', 'fc.', 'fc1.'])):
                    param.requires_grad = False
                else:
                    param.requires_grad = True
    else:
        model.eval()
        anchor_model.eval()
        for idx in range(len(models)):
            models[idx].eval()
    running_loss = 0
    running_correct = 0
    ce_anchor_loss = 0
    for (batch_id, (datas, target)) in enumerate(data_loader):
        data = datas[0]
        data = data.to(device)
        data_con = datas[1]
        data_con = data_con.to(device)
        target = target.to(device)
        if phase == 'training':
            (_, fe_origi, _) = model(data, target)
            (_, fe_origi2, _) = model(data_con, target)
            (_, ancho_fe, _) = anchor_model(data, target)
            (_, ancho_fe2, _) = anchor_model(data_con, target)
            fes = []
            fes_2 = []
            with torch.no_grad():
                for idx in range(len(models)):
                    if idx == now_id:
                        continue
                    (_, fe_1, _) = models[idx](data, target)
                    (_, fe_2, _) = models[idx](data_con, target)
                    fes.append(fe_1)
                    fes_2.append(fe_2)
            fes_stack = torch.stack(fes)
            sim_fe = _fedpalm_similarity(fe_origi, fes_stack)
            sim_fe_anchor = _fedpalm_similarity(ancho_fe, fes_stack)
            fes_stack_2 = torch.stack(fes_2)
            sim_fe2 = _fedpalm_similarity(fe_origi2, fes_stack_2)
            sim_fe2_anchor = _fedpalm_similarity(ancho_fe2, fes_stack_2)
            if hasattr(model, 'alpha') and hasattr(model, 'beta'):
                local_fe = model.alpha * fe_origi + model.beta * sim_fe
                local_fe2 = model.alpha * fe_origi2 + model.beta * sim_fe2
            else:
                raise RuntimeError('阶段2需要模型具有可学习的alpha和beta参数！请使用ccnet模型。')
            if hasattr(anchor_model, 'alpha') and hasattr(anchor_model, 'beta'):
                anchor_fe = anchor_model.alpha * ancho_fe + anchor_model.beta * sim_fe_anchor
                anchor_fe2 = anchor_model.alpha * ancho_fe2 + anchor_model.beta * sim_fe2_anchor
            else:
                raise RuntimeError('阶段2需要锚点模型具有可学习的alpha和beta参数！请使用ccnet模型。')
            local_fe_2048 = local_fe[:, 4096:]
            local_fe2_2048 = local_fe2[:, 4096:]
            anchor_fe_2048 = anchor_fe[:, 4096:]
            anchor_fe2_2048 = anchor_fe2[:, 4096:]
            output = model.arclayer_(model.drop(local_fe_2048), target)
            anch_output = anchor_model.arclayer_(anchor_model.drop(anchor_fe_2048), target)
            ce_local = criterion(output, target)
            local_fe_pair = torch.cat([local_fe.unsqueeze(1), local_fe2.unsqueeze(1)], dim=1)
            ce_local_contrast = con_criterion(local_fe_pair, target)
            loss_local = weight1 * ce_local + weight2 * ce_local_contrast
            ce_anchor = criterion(anch_output, target)
            anchor_fe_pair = torch.cat([anchor_fe.unsqueeze(1), anchor_fe2.unsqueeze(1)], dim=1)
            ce_anchor_contrast = con_criterion(anchor_fe_pair, target)
            loss_anchor = weight1 * ce_anchor + weight2 * ce_anchor_contrast
            loss = loss_local + loss_anchor
            optimize.zero_grad()
            anch_optimize.zero_grad()
            loss.backward()
            optimize.step()
            anch_optimize.step()
        else:
            with torch.no_grad():
                (_, fe_origi, _) = model(data, target)
                (_, fe_origi2, _) = model(data_con, target)
                (_, ancho_fe, _) = anchor_model(data, target)
                (_, ancho_fe2, _) = anchor_model(data_con, target)
                fes = []
                fes_2 = []
                for idx in range(len(models)):
                    if idx == now_id:
                        continue
                    (_, fe_1, _) = models[idx](data, target)
                    (_, fe_2, _) = models[idx](data_con, target)
                    fes.append(fe_1)
                    fes_2.append(fe_2)
                fes_stack = torch.stack(fes)
                sim_fe = _fedpalm_similarity(fe_origi, fes_stack)
                sim_fe_anchor = _fedpalm_similarity(ancho_fe, fes_stack)
                fes_stack_2 = torch.stack(fes_2)
                sim_fe2 = _fedpalm_similarity(fe_origi2, fes_stack_2)
                sim_fe2_anchor = _fedpalm_similarity(ancho_fe2, fes_stack_2)
                if hasattr(model, 'alpha') and hasattr(model, 'beta'):
                    local_fe = model.alpha * fe_origi + model.beta * sim_fe
                    local_fe2 = model.alpha * fe_origi2 + model.beta * sim_fe2
                else:
                    raise RuntimeError('阶段2需要模型具有可学习的alpha和beta参数！')
                if hasattr(anchor_model, 'alpha') and hasattr(anchor_model, 'beta'):
                    anchor_fe = anchor_model.alpha * ancho_fe + anchor_model.beta * sim_fe_anchor
                    anchor_fe2 = anchor_model.alpha * ancho_fe2 + anchor_model.beta * sim_fe2_anchor
                else:
                    raise RuntimeError('阶段2需要锚点模型具有可学习的alpha和beta参数！')
                local_fe_2048 = local_fe[:, 4096:]
                anchor_fe_2048 = anchor_fe[:, 4096:]
                output = model.arclayer_(model.drop(local_fe_2048), target)
                anch_output = anchor_model.arclayer_(anchor_model.drop(anchor_fe_2048), target)
                ce_local = criterion(output, target)
                local_fe_pair = torch.cat([local_fe.unsqueeze(1), local_fe2.unsqueeze(1)], dim=1)
                ce_local_contrast = con_criterion(local_fe_pair, target)
                loss_local = weight1 * ce_local + weight2 * ce_local_contrast
                ce_anchor = criterion(anch_output, target)
                anchor_fe_pair = torch.cat([anchor_fe.unsqueeze(1), anchor_fe2.unsqueeze(1)], dim=1)
                ce_anchor_contrast = con_criterion(anchor_fe_pair, target)
                loss_anchor = weight1 * ce_anchor + weight2 * ce_anchor_contrast
                loss = loss_local + loss_anchor
        running_loss += loss.data.cpu().numpy()
        ce_anchor_loss += ce_anchor.data.cpu().numpy()
        preds = output.data.max(dim=1, keepdim=True)[1]
        running_correct += preds.eq(target.data.view_as(preds)).cpu().sum().numpy()
    total = len(data_loader.dataset)
    loss = running_loss / total
    an_loss = ce_anchor_loss / total
    accuracy = 100.0 * running_correct / total
    if epoch % 1 == 0:
        print(f"Epoch {epoch} [stage 2]: loss={loss:.5f}, anchor loss={an_loss:.5f}, ACC={accuracy:.3f}%")
    return (loss, accuracy)


def _fit_psfed_palm(args, train, query_paths, output, checkpoints, device):
    set_seed(args.seed)
    loaders = [_loader(path, args.batch_size, args.num_workers, augment=True, shuffle=True) for path in train]
    server = co3net(args.id_num).to(device)
    # The native run initialized three extra networks before the fusion predictor.
    for _ in range(3):
        co3net(args.id_num)
    predictor = SimpleWeightPredictor(args.id_num, hidden_dim=args.hidden_dim)
    predictors = [copy.deepcopy(predictor) for _ in PAIR_NAMES]
    clients = [copy.deepcopy(server) for _ in MODALITIES]
    auxiliary = [copy.deepcopy(server) for _ in PAIR_NAMES]
    optimizers = [torch.optim.Adam(model.parameters(), lr=args.lr) for model in clients]
    schedulers = [torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.redstep, gamma=0.8)
                  for optimizer in optimizers]
    criterion = nn.CrossEntropyLoss()
    contrastive = SupConLoss(temperature=args.temp, base_temperature=args.temp)
    for round_index in range(args.com):
        print(f"PS-FedPalm communication round {round_index + 1}/{args.com}")
        for index, (name, client, loader, optimizer, scheduler) in enumerate(
                zip(MODALITIES, clients, loaders, optimizers, schedulers)):
            print(name)
            for epoch in range(args.epoch_num):
                for phase in ("training", "testing"):
                    _fit_psfed_client(epoch, client, loader, server, auxiliary[index // 2],
                                      criterion, contrastive, args, device, optimizer, phase)
                scheduler.step()
        for index, pair_model in enumerate(auxiliary):
            _aggregate(pair_model, clients[2 * index:2 * index + 2], broadcast=False, average_counters=False)
        _aggregate(server, clients, broadcast=True, average_counters=False)

    for index, model in enumerate(clients):
        torch.save(model.state_dict(), checkpoints / f"model_client_{index}.pth")
    print(f"PS-FedPalm checkpoints saved to {checkpoints}")
    _run_fusion(args, clients, None, predictors, train, query_paths, output, device)
    for index, model in enumerate(clients):
        def extract(loader):
            return _extract_features(model, loader, device, logits=False)
        gallery = _loader(train[index], FUSION_BATCH_SIZE, args.num_workers, augment=True)
        query = _loader(query_paths[index], FUSION_BATCH_SIZE, args.num_workers, augment=False)
        _evaluate_single(args, MODALITIES[index], gallery, query, extract, output)


def _fit_fedpalm_group(args, group, train, query_paths, output, checkpoints, device):
    indices = range(group, len(MODALITIES), 2)
    names = [MODALITIES[index] for index in indices]
    train_files = [train[index] for index in indices]
    query_files = [query_paths[index] for index in indices]

    def loaders(paths, *, augment, shuffle):
        return [_loader(path, args.batch_size, args.num_workers, augment=augment, shuffle=shuffle, fedpalm=True)
                for path in paths]

    training = loaders(train_files, augment=True, shuffle=True)
    validation = loaders(query_files, augment=True, shuffle=True)
    galleries = loaders(train_files, augment=False, shuffle=False)
    queries = loaders(query_files, augment=False, shuffle=False)

    server = FedPalmCCNet(args.id_num).to(device)
    # Preserve the initializations of the native local-server and best models.
    for _ in range(2):
        FedPalmCCNet(args.id_num)
    clients = [copy.deepcopy(server) for _ in names]
    anchors = [copy.deepcopy(server) for _ in names]
    anchor_optimizers = [torch.optim.Adam(model.parameters(), lr=args.lr) for model in anchors]
    anchor_schedulers = [torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.redstep, gamma=0.8)
                         for optimizer in anchor_optimizers]
    optimizers = [torch.optim.Adam(model.parameters(), lr=args.lr) for model in clients]
    schedulers = [torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.redstep, gamma=0.8)
                  for optimizer in optimizers]
    criterion = nn.CrossEntropyLoss()
    contrastive = SupConLoss(temperature=args.temp, base_temperature=args.temp)
    best_client = [0.0] * len(clients)
    best_accuracy = 0.0
    stage_threshold = 2 * args.com // 3
    for round_index in range(args.com):
        use_teim = round_index >= stage_threshold
        fit = _fit_fedpalm_stage2 if use_teim else _fit_fedpalm_stage1
        print(f"FedPalm Group {group + 1} round {round_index + 1}/{args.com} (TEIM {'on' if use_teim else 'off'})")
        round_accuracies = []
        for index, name in enumerate(names):
            print(name)
            for epoch in range(args.epoch_num):
                fit(epoch, clients[index], clients, anchors[index], training[index], index,
                    anch_optimize=anchor_optimizers[index], optimize=optimizers[index],
                    criterion=criterion, con_criterion=contrastive, weight1=args.weight1, weight2=args.weight2,
                    device=device, phase="training")
                _, accuracy = fit(
                    epoch, clients[index], clients, anchors[index], validation[index], index,
                    criterion=criterion, con_criterion=contrastive, weight1=args.weight1, weight2=args.weight2,
                    device=device, phase="testing",
                )
                schedulers[index].step()
                anchor_schedulers[index].step()
                round_accuracies.append(accuracy)
            if accuracy >= best_client[index]:
                best_client[index] = accuracy
                torch.save(clients[index].state_dict(), checkpoints / f"best_{index}_net_params_best.pth")
        _aggregate(server, anchors, broadcast=True, average_counters=True)
        accuracy = sum(round_accuracies) / len(round_accuracies)
        if accuracy >= best_accuracy:
            best_accuracy = accuracy
            torch.save(server.state_dict(), checkpoints / "net_params_best.pth")
            for index, (client, anchor) in enumerate(zip(clients, anchors)):
                torch.save(client.state_dict(), checkpoints / f"_id_{index}_net_params_best.pth")
                torch.save(anchor.state_dict(), checkpoints / f"_anchor_{index}_net_params_best.pth")
        if round_index == 0 or round_index == args.com - 1:
            torch.save(server.state_dict(), checkpoints / "net_params.pth")
            for index, client in enumerate(clients):
                torch.save(client.state_dict(), checkpoints / f"com_{round_index}_id_{index}_net_params.pth")
        if round_index > 0 and round_index % 100 == 0:
            _evaluate_fedpalm_group(args, names, galleries, queries, clients, server, output / f"round_{round_index}", device)

    torch.save(server.state_dict(), checkpoints / "final_server_model.pth")
    for index, (client, anchor) in enumerate(zip(clients, anchors)):
        torch.save(client.state_dict(), checkpoints / f"final_client_{index}_model.pth")
        torch.save(anchor.state_dict(), checkpoints / f"final_anchor_{index}_model.pth")
    _evaluate_fedpalm_group(args, names, galleries, queries, clients, server, output, device)
    print(f"FedPalm Group {group + 1} checkpoints saved to {checkpoints}")


def _evaluate_fedpalm_group(args, names, galleries, queries, clients, server, output, device):
    server.eval()
    for client in clients:
        client.eval()
    for index, (name, gallery, query) in enumerate(zip(names, galleries, queries)):
        def extract(loader):
            features, labels = [], []
            with torch.no_grad():
                for images, target in loader:
                    data = images[0].to(device)
                    original = clients[index](data)[1]
                    other = torch.stack([model(data)[1] for slot, model in enumerate(clients) if slot != index])
                    shared = _fedpalm_similarity(original, other)
                    features.append((shared * 0.2 + server(data)[1] * 0.8).cpu().numpy())
                    labels.append(target.numpy())
            return np.concatenate(features), np.concatenate(labels)
        _evaluate_single(args, name, gallery, query, extract, output)


def _seed_fusion(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_fedpalm_fusion_models(args, directories, device):
    groups = []
    for directory in directories:
        group = []
        for index in range(3):
            client = FedPalmCCNet(args.id_num).to(device)
            anchor = FedPalmCCNet(args.id_num).to(device)
            for model, kind in ((client, "client"), (anchor, "anchor")):
                state = torch.load(directory / f"final_{kind}_{index}_model.pth", map_location=device, weights_only=True)
                model.load_state_dict(state)
                model.eval()
            group.append((client, anchor))
        groups.append(group)
    pairs = [pair for client_models in zip(*groups) for pair in client_models]
    return [client for client, _ in pairs], [anchor for _, anchor in pairs]


def _extract_features(model, loader, device, *, logits):
    features, labels, outputs = [], [], []
    model.eval()
    with torch.no_grad():
        for images, target in loader:
            data = images[0].to(device)
            if logits:
                outputs.append(model(data, target.to(device))[0].cpu().numpy())
            features.append(model.getFeatureCode(data).cpu().numpy())
            labels.append(target.numpy())
    data = np.concatenate(features), np.concatenate(labels)
    return (np.concatenate(outputs), *data) if logits else data


def _train_fusion(args, first, second, predictor, paths, checkpoint, device, *, fedpalm):
    # PS-FedPalm's original fusion fit resets to 42 for every pair.
    _seed_fusion(args.seed if fedpalm else 42)
    batch_size = args.batch_size if fedpalm else FUSION_BATCH_SIZE
    loaders = [_loader(path, batch_size, args.num_workers, augment=True, fedpalm=fedpalm) for path in paths]
    outputs = []
    expected_labels = None
    for model, loader in zip((first, second), loaders):
        logits, _, labels = _extract_features(model, loader, device, logits=True)
        if expected_labels is not None and not np.array_equal(expected_labels, labels):
            raise ValueError("Fusion training identities do not align")
        expected_labels = labels
        outputs.append(torch.as_tensor(logits, dtype=torch.float32, device=device))
    output1, output2 = outputs
    target = torch.as_tensor(expected_labels, dtype=torch.long, device=device)
    predictor.to(device)
    with torch.no_grad():
        accuracy1 = (output1.argmax(dim=1) == target).float().mean().item() * 100
        accuracy2 = (output2.argmax(dim=1) == target).float().mean().item() * 100
        ideal = calculate_ideal_weights(output1, output2, target)
    if not fedpalm and accuracy1 == 0 and accuracy2 == 0:
        print("PS-FedPalm fusion skipped because both training accuracies are zero")
        return

    optimizer = torch.optim.Adam(predictor.parameters(), lr=args.wn_lr, weight_decay=args.wn_weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.wn_step_size, gamma=args.wn_gamma)
    best_accuracy = 0.0
    best_epoch = None
    for epoch in range(args.wn_epochs):
        predictor.train()
        optimizer.zero_grad()
        weights = predictor(output1, output2)
        fused = weights[:, :1] * output1 + weights[:, 1:] * output2
        supervision = F.mse_loss(weights, ideal)
        if fedpalm:
            loss = 0 * F.cross_entropy(fused, target) + supervision
        else:
            loss = supervision - 0.01 * torch.var(weights[:, 0])
        if not torch.isfinite(loss):
            print(f"Nonfinite fusion loss at epoch {epoch + 1}")
            break
        loss.backward()
        if not fedpalm:
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        predictor.eval()
        # The native baselines rank epochs using the predictions made before this optimizer step.
        accuracy = (fused.detach().argmax(dim=1) == target).float().mean().item() * 100
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch + 1
            torch.save(predictor.state_dict(), checkpoint)
        if epoch % 20 == 0:
            print(f"MetaFuse epoch {epoch + 1}: loss={loss.item():.6f}, train ACC={accuracy:.3f}%")
    if best_epoch is not None:
        predictor.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        print(f"MetaFuse selected epoch {best_epoch}: train ACC={best_accuracy:.3f}%")


def _angular_distances(query, gallery):
    return np.array([
        [np.arccos(np.clip(np.dot(probe, reference), -1, 1)) / np.pi for reference in gallery]
        for probe in query
    ])


def _write_scores(args, name, folder, distances, gallery_labels, query_labels, *, weights=None):
    folder.mkdir(parents=True, exist_ok=True)
    labels = np.where(query_labels[:, None] == gallery_labels, 1, -1)
    scores = distances.reshape(-1)
    truth = labels.reshape(-1)
    if not np.isfinite(scores).all() or set(np.unique(truth)) != {-1, 1}:
        raise ValueError(f"{name}: EER requires finite scores and both genuine and impostor matches")
    rank1 = float((labels[np.arange(len(query_labels)), distances.argmin(axis=1)] == 1).mean() * 100)
    fpr, tpr, _ = roc_curve(truth, -scores, pos_label=1)
    eer = float(brentq(lambda value: 1 - value - interp1d(fpr, tpr)(value), 0, 1) * 100)
    metrics = {"name": name, "seed": args.seed, "acc_percent": rank1, "eer_percent": eer,
               "score_direction": "lower_is_better"}
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    payload = {"scores": scores, "labels": truth, "ntest": len(query_labels), "ntrain": len(gallery_labels)}
    if weights is not None:
        payload["query_weights"] = weights
    np.savez_compressed(folder / "scores.npz", **payload)
    verify_dir = folder / "veriEER"
    verify_dir.mkdir(exist_ok=True)
    with (verify_dir / "scores_VeriEER.txt").open("w", encoding="ascii") as file:
        file.writelines(f"{score} {label}\n" for score, label in zip(scores, truth))
    save_roc_data_and_plot(scores, truth, str(folder), name)
    print(f"{name}: Rank-1={rank1:.3f}%, EER={eer:.6f}%")
    return metrics


def _evaluate_single(args, name, gallery, query, extract, output):
    gallery_features, gallery_labels = extract(gallery)
    query_features, query_labels = extract(query)
    distances = _angular_distances(query_features, gallery_features)
    return _write_scores(args, name, output / "single" / name, distances, gallery_labels, query_labels)


def _run_fusion(args, clients, anchors, predictors, train, query_paths, output, device):
    fedpalm = anchors is not None
    fusion_dir = output / "fusion"
    fusion_dir.mkdir()
    pair_slots = [(0, 1), (2, 3), (4, 5)]
    for name, (first, second), predictor in zip(PAIR_NAMES, pair_slots, predictors):
        folder = fusion_dir / name
        folder.mkdir()
        _train_fusion(args, clients[first], clients[second], predictor, (train[first], train[second]),
                      folder / "best_weight_network.pth", device, fedpalm=fedpalm)
        torch.save(predictor.state_dict(), folder / "weight_predictor.pth")

    results = []
    for name, slots, predictor in zip(PAIR_NAMES, pair_slots, predictors):
        galleries = [_loader(train[index], FUSION_BATCH_SIZE, args.num_workers,
                              augment=not fedpalm, fedpalm=fedpalm) for index in slots]
        queries = [_loader(query_paths[index], FUSION_BATCH_SIZE, args.num_workers,
                            augment=False, fedpalm=fedpalm) for index in slots]
        gallery_data = [_extract_features(clients[index], loader, device, logits=True)
                        for index, loader in zip(slots, galleries)]
        query_data = [_extract_features(clients[index], loader, device, logits=True)
                      for index, loader in zip(slots, queries)]
        gallery_labels, query_labels = gallery_data[0][2], query_data[0][2]
        if not np.array_equal(gallery_labels, gallery_data[1][2]) or not np.array_equal(query_labels, query_data[1][2]):
            raise ValueError(f"{name}: unaligned fusion gallery/query identities")
        modality_distances = [_angular_distances(query[1], gallery[1])
                              for query, gallery in zip(query_data, gallery_data)]
        if fedpalm:
            anchor_galleries = [_extract_features(anchors[index], loader, device, logits=True)[1]
                                for index, loader in zip(slots, galleries)]
            anchor_queries = [_extract_features(anchors[index], loader, device, logits=True)[1]
                              for index, loader in zip(slots, queries)]
            modality_distances = [(distances + _angular_distances(query, gallery)) / 2
                                  for distances, query, gallery in zip(modality_distances, anchor_queries, anchor_galleries)]
        test_logits = [torch.as_tensor(item[0], dtype=torch.float32, device=device) for item in query_data]
        predictor.eval()
        with torch.no_grad():
            weights = predictor(*test_logits).cpu().numpy()
        distances = weights[:, :1] * modality_distances[0] + weights[:, 1:] * modality_distances[1]
        results.append(_write_scores(args, name, fusion_dir / name, distances, gallery_labels, query_labels, weights=weights))
    (fusion_dir / "fusion_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def _prepare(args, method):
    output = args.output_dir / method / f"seed_{args.seed}"
    checkpoints = output / "models"
    if args.model_save_dir is not None:
        checkpoints = args.model_save_dir / method / f"seed_{args.seed}"
    if output.exists() or checkpoints.exists():
        raise FileExistsError(f"Use a fresh output location: {output} / {checkpoints}")
    output.mkdir(parents=True)
    if checkpoints != output:
        checkpoints.mkdir(parents=True)
    return output, checkpoints


def _legacy_fusion(args, models, predictors, train, query, output):
    for pair, name in enumerate(PAIR_NAMES):
        first = 2 * pair
        second = first + 1
        folder = output / "fusion" / name
        predictors[pair] = train_weight_network(
            models[first], models[second], predictors[pair], train[first], train[second], args,
            checkpoint_path=folder / "best_weight_network.pth",
        )

    for pair, name in enumerate(PAIR_NAMES):
        first = 2 * pair
        second = first + 1
        folder = output / "fusion" / name
        test_with_weight_network(
            models[first], models[second], predictors[pair], train[first], train[second],
            query[first], query[second], path_rst=folder, roc_save_dir=folder, test_name=name,
            num_workers=args.num_workers,
        )


if __name__ == "__main__":
    args = parser.parse_args()
    if min(args.com, args.epoch_num, args.batch_size, args.wn_epochs, args.redstep) < 1:
        parser.error("rounds, epochs, batch size and scheduler step must be positive")
    if args.id_num < 2:
        parser.error("--id_num must be at least 2")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.gpu_id is not None and args.gpu_id < 0:
        parser.error("--gpu_id must be nonnegative")
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None and args.gpu_id is not None:
        device = torch.device("cuda", args.gpu_id)
    try:
        train, query = _lists(args.data_dir, args.id_num)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    run_ids = (args.run_id,) if args.run_id is not None else tuple(METHODS)

    for run_id in run_ids:
        method = METHODS[run_id]
        output, checkpoints = _prepare(args, method)
        print(f"{method} (run_id={run_id}, seed={args.seed})")

        # pFedLA
        if run_id == 0:
            set_seed(args.seed)
            num_classes = args.id_num
            weight1 = args.weight1
            weight2 = args.weight2
            names = MODALITIES
            train_set_files, test_set_files = train, query
            train_datas = paired_loaders(train, args.batch_size, args.num_workers)

            server_model = co3net(num_classes=num_classes).to(device)
            for _ in range(3):
                co3net(num_classes=num_classes)

            weight_predictor = SimpleWeightPredictor(input_dim=num_classes, hidden_dim=args.hidden_dim)
            weight_predictors = [copy.deepcopy(weight_predictor) for _ in PAIR_NAMES]

            models = [copy.deepcopy(server_model) for _ in names]
            optimizers = [torch.optim.Adam(model.parameters(), lr=args.lr) for model in models]
            schedulers = [lr_scheduler.StepLR(optimizer, step_size=args.redstep, gamma=0.8)
                          for optimizer in optimizers]
            client_weights = [1 / 3 for _ in PAIR_NAMES]
            criterion = nn.CrossEntropyLoss()
            con_criterion = SupConLoss(temperature=args.temp, base_temperature=args.temp)

            base_log_path = output / "logs"
            base_log_path.mkdir()
            log_file_paths = [base_log_path / f"training_log_client_{index}.txt" for index in range(len(names))]
            for log_file_path in log_file_paths:
                log_file_path.write_text(f"{method}\n{datetime.datetime.now()}\n", encoding="utf-8")
            single_dir = os.path.join(output, "single", "")

            from collections import OrderedDict



            class Linear(nn.Module):


                def __init__(self, in_features, out_features):
                    super().__init__()
                    self.weight = nn.Parameter(torch.empty(out_features, in_features))
                    self.bias = nn.Parameter(torch.empty(out_features))
                    nn.init.uniform_(self.weight)
                    nn.init.constant_(self.bias, 0.0)

                def forward(self, x):
                    return F.linear(x, self.weight, self.bias)


            class HyperNetwork(nn.Module):


                def __init__(self, embedding_dim, client_num, hidden_dim, backbone_model, K=0, device='cuda'):
                    super(HyperNetwork, self).__init__()
                    self.device = device
                    self.K = K
                    self.client_num = client_num


                    self.embedding = nn.Embedding(client_num, embedding_dim).to(device)


                    self.blocks_name = self._get_block_names(backbone_model)


                    self.client_hn_params = {}
                    for client_id in range(client_num):
                        self.client_hn_params[client_id] = {
                            'mlp': nn.Sequential(
                                nn.Linear(embedding_dim, hidden_dim),
                                nn.ReLU(),
                                nn.Linear(hidden_dim, hidden_dim),
                                nn.ReLU(),
                                nn.Linear(hidden_dim, hidden_dim),
                                nn.ReLU(),
                            ).to(device),
                            'fc': {name: Linear(hidden_dim, client_num).to(device)
                                   for name in self.blocks_name}
                        }

                    self.current_client_id = None
                    self.mlp = None
                    self.fc_layers = {}
                    self.retain_blocks = []

                def _get_block_names(self, model):

                    blocks = set()
                    for name, _ in model.named_parameters():
                        block_name = name.split('.')[0]
                        blocks.add(block_name)
                    return sorted(list(blocks))

                def mlp_parameters(self):

                    return list(filter(lambda p: p.requires_grad, self.mlp.parameters()))

                def fc_layer_parameters(self):

                    params_list = []
                    for block, fc in self.fc_layers.items():
                        if block not in self.retain_blocks:
                            params_list += list(filter(lambda p: p.requires_grad, fc.parameters()))
                    return params_list

                def emd_parameters(self):

                    return list(self.embedding.parameters())

                def forward(self, client_id):

                    self.current_client_id = client_id
                    self.retain_blocks = []


                    emd = self.embedding(torch.tensor(client_id, dtype=torch.long, device=self.device))


                    self.load_hn(client_id)


                    feature = self.mlp(emd)


                    alpha = {block: F.relu(self.fc_layers[block](feature))
                             for block in self.blocks_name}


                    default_weight = torch.tensor(
                        [i == client_id for i in range(self.client_num)],
                        dtype=torch.float, device=self.device
                    )


                    if self.K > 0:
                        blocks_name = []
                        self_weights = []
                        with torch.no_grad():
                            for name, weight in alpha.items():
                                blocks_name.append(name)
                                self_weights.append(weight[client_id])
                            _, topk_weights_idx = torch.topk(torch.tensor(self_weights), self.K)

                        for i in topk_weights_idx:
                            alpha[blocks_name[i]] = default_weight
                            self.retain_blocks.append(blocks_name[i])

                    return alpha, self.retain_blocks

                def load_hn(self, client_id):

                    self.mlp = self.client_hn_params[client_id]['mlp']
                    self.fc_layers = self.client_hn_params[client_id]['fc']

                def save_hn(self, client_id):

                    self.client_hn_params[client_id]['mlp'] = self.mlp
                    self.client_hn_params[client_id]['fc'] = self.fc_layers



            def pFedLA_communication(hypernet, models, client_id, local_to_global_id, device='cuda'):

                alpha, retain_blocks = hypernet(client_id)


                param_names = list(models[0].state_dict().keys())
                all_params = {}

                for name in param_names:
                    all_params[name] = torch.stack([
                        model.state_dict()[name].to(device)
                        for model in models
                    ], dim=-1)


                aggregated_params = OrderedDict()
                default_weight = torch.tensor(
                    [i == client_id for i in range(len(models))],
                    dtype=torch.float, device=device
                )

                for name in param_names:

                    if 'num_batches_tracked' in name:
                        aggregated_params[name] = models[client_id].state_dict()[name]
                        continue


                    is_classification_layer = any(pattern in name for pattern in ['fc1', 'arclayer_', 'drop'])

                    if is_classification_layer:

                        aggregated_params[name] = models[client_id].state_dict()[name]
                        continue


                    block_name = name.split('.')[0]


                    if block_name in alpha:
                        a = alpha[block_name]
                    else:
                        a = default_weight


                    if a.sum() == 0:
                        a = default_weight
                    a = a / a.sum()


                    aggregated_params[name] = torch.sum(
                        a * all_params[name], dim=-1
                    )

                return aggregated_params, retain_blocks



            def update_hypernetwork(hypernet, client_id, delta_theta, retain_blocks,
                                    aggregated_params, hn_lr=5e-3):


                grad_outputs = []
                trainable_params = []

                for name, diff in delta_theta.items():
                    if 'num_batches_tracked' in name:
                        continue


                    is_classification_layer = any(pattern in name for pattern in ['fc1', 'arclayer_', 'drop'])
                    if is_classification_layer:
                        continue

                    block_name = name.split('.')[0]

                    if block_name not in retain_blocks:
                        if name in aggregated_params and aggregated_params[name].requires_grad:
                            grad_outputs.append(diff)
                            trainable_params.append(aggregated_params[name])

                if len(grad_outputs) == 0:
                    hypernet.save_hn(client_id)
                    return


                try:

                    hn_grads = torch.autograd.grad(
                        outputs=trainable_params,
                        inputs=hypernet.mlp_parameters() +
                               hypernet.fc_layer_parameters() +
                               hypernet.emd_parameters(),
                        grad_outputs=grad_outputs,
                        allow_unused=True,
                        create_graph=False
                    )


                    mlp_param_num = len(hypernet.mlp_parameters())
                    fc_param_num = len(hypernet.fc_layer_parameters())

                    mlp_grads = hn_grads[:mlp_param_num]
                    fc_grads = hn_grads[mlp_param_num:mlp_param_num + fc_param_num]
                    emd_grads = hn_grads[mlp_param_num + fc_param_num:]


                    grad_count = 0
                    for param, grad in zip(hypernet.mlp_parameters(), mlp_grads):
                        if grad is not None and not torch.isnan(grad).any():
                            param.data -= hn_lr * grad
                            grad_count += 1

                    for param, grad in zip(hypernet.fc_layer_parameters(), fc_grads):
                        if grad is not None and not torch.isnan(grad).any():
                            param.data -= hn_lr * grad
                            grad_count += 1

                    for param, grad in zip(hypernet.emd_parameters(), emd_grads):
                        if grad is not None and not torch.isnan(grad).any():
                            param.data -= hn_lr * grad
                            grad_count += 1


                    if grad_count == 0:
                        print(f" [警告: 客户端{client_id}无有效梯度]", end="")

                except Exception as e:
                    print(f"\n  Warning: Failed to update hypernetwork for client {client_id}: {e}")


                hypernet.save_hn(client_id)



            print('pFedLA Dual Modality')


            embedding_dim = 100
            hidden_dim = 100
            K = 0
            hn_lr = 5e-3


            hypernet_modality1 = HyperNetwork(
                embedding_dim=embedding_dim,
                client_num=3,
                hidden_dim=hidden_dim,
                backbone_model=models[0],
                K=K,
                device=device
            )


            hypernet_modality2 = HyperNetwork(
                embedding_dim=embedding_dim,
                client_num=3,
                hidden_dim=hidden_dim,
                backbone_model=models[1],
                K=K,
                device=device
            )





            blocks_modality1 = hypernet_modality1.blocks_name

            blocks_modality2 = hypernet_modality2.blocks_name

            modality1_indices = [0, 2, 4]
            modality2_indices = [1, 3, 5]


            global_to_local = {
                0: 0, 2: 1, 4: 2,
                1: 0, 3: 1, 5: 2
            }

            for com in range(args.com):
                print(f"Communication Round {com + 1}/{args.com}")

                modality1_models = [models[0], models[2], models[4]]
                for local_idx, global_idx in enumerate(modality1_indices):
                    print(f"[{names[global_idx]}] Modality 1 (local_id={local_idx})")


                    aggregated_params, retain_blocks = pFedLA_communication(
                        hypernet_modality1, modality1_models, local_idx, global_to_local, device
                    )


                    hypernet_modality1(local_idx)

                    for name, param in models[global_idx].named_parameters():
                        if name in aggregated_params:
                            param.data = aggregated_params[name].data

                            param.requires_grad = True


                    delta_theta = None
                    for epoch in range(args.epoch_num):
                        train_loss, train_accuracy, delta_theta = fit(
                            run_id, epoch, models[global_idx], train_datas[global_idx],
                            optimize=optimizers[global_idx], phase='training'
                        )
                        train_loss1, train_accuracy1, _ = fit(
                            run_id, epoch, models[global_idx], train_datas[global_idx],
                            optimize=optimizers[global_idx], phase='testing'
                        )

                    schedulers[global_idx].step()


                    if delta_theta is not None:
                        update_hypernetwork(
                            hypernet_modality1, local_idx, delta_theta, retain_blocks,
                            aggregated_params, hn_lr
                        )



                    with open(log_file_paths[global_idx], 'a') as log_file:
                        log_file.write(f"{com} {train_loss1} {train_accuracy1} blocks={retain_blocks}\n")


                modality2_models = [models[1], models[3], models[5]]
                for local_idx, global_idx in enumerate(modality2_indices):
                    print(f"[{names[global_idx]}] Modality 2 (local_id={local_idx})")


                    aggregated_params, retain_blocks = pFedLA_communication(
                        hypernet_modality2, modality2_models, local_idx, global_to_local, device
                    )


                    hypernet_modality2(local_idx)

                    for name, param in models[global_idx].named_parameters():
                        if name in aggregated_params:
                            param.data = aggregated_params[name].data

                            param.requires_grad = True


                    delta_theta = None
                    for epoch in range(args.epoch_num):
                        train_loss, train_accuracy, delta_theta = fit(
                            run_id, epoch, models[global_idx], train_datas[global_idx],
                            optimize=optimizers[global_idx], phase='training'
                        )
                        train_loss1, train_accuracy1, _ = fit(
                            run_id, epoch, models[global_idx], train_datas[global_idx],
                            optimize=optimizers[global_idx], phase='testing'
                        )

                    schedulers[global_idx].step()


                    if delta_theta is not None:
                        update_hypernetwork(
                            hypernet_modality2, local_idx, delta_theta, retain_blocks,
                            aggregated_params, hn_lr
                        )



                    with open(log_file_paths[global_idx], 'a') as log_file:
                        log_file.write(f"{com} {train_loss1} {train_accuracy1} blocks={retain_blocks}\n")



            model_save_path = checkpoints

            for i in range(6):
                model_filename = f"{names[i]}_pFedLA_model.pth"
                model_save_file = os.path.join(model_save_path, model_filename)
                torch.save(models[i].state_dict(), model_save_file)
                print(f"已保存模型 {names[i]} 权重到: {model_save_file}")

            print("所有模型权重保存完成！\n")


            for model in models:
                model.eval()
                for param in model.parameters():
                    param.requires_grad = False

            _legacy_fusion(args, models, weight_predictors, train, query, output)
            avgacc = 0
            avgeer = 0
            for model, name, gallery, probe in zip(models, names, train, query):
                print(name, '->', name)
                folder = os.path.join(single_dir, f"{name}2{name}_best", "")
                test0(model, gallery, probe, folder)

        # fedfv
        if run_id == 2:
            set_seed(args.seed)
            num_classes = args.id_num
            weight1 = args.weight1
            weight2 = args.weight2
            names = MODALITIES
            train_set_files, test_set_files = train, query
            train_datas = paired_loaders(train, args.batch_size, args.num_workers)

            server_model = co3net(num_classes=num_classes).to(device)
            for _ in range(3):
                co3net(num_classes=num_classes)

            weight_predictor = SimpleWeightPredictor(input_dim=num_classes, hidden_dim=args.hidden_dim)
            weight_predictors = [copy.deepcopy(weight_predictor) for _ in PAIR_NAMES]

            models = [copy.deepcopy(server_model) for _ in names]
            optimizers = [torch.optim.Adam(model.parameters(), lr=args.lr) for model in models]
            schedulers = [lr_scheduler.StepLR(optimizer, step_size=args.redstep, gamma=0.8)
                          for optimizer in optimizers]
            client_weights = [1 / 3 for _ in PAIR_NAMES]
            criterion = nn.CrossEntropyLoss()
            con_criterion = SupConLoss(temperature=args.temp, base_temperature=args.temp)

            base_log_path = output / "logs"
            base_log_path.mkdir()
            log_file_paths = [base_log_path / f"training_log_client_{index}.txt" for index in range(len(names))]
            for log_file_path in log_file_paths:
                log_file_path.write_text(f"{method}\n{datetime.datetime.now()}\n", encoding="utf-8")
            single_dir = os.path.join(output, "single", "")

            print('fedfv')
            for com in range(args.com):
                print(f"\nCommunication Round {com + 1}/{args.com}")

                # 1. 客户端本地训练
                for idx in range(6):
                    print(com, names[idx])
                    for epoch in range(args.epoch_num):
                        train_loss, train_accuracy, _ = fit(run_id,
                                                            epoch, models[idx], train_datas[idx],
                                                            optimize=optimizers[idx], phase='training'
                                                            )
                        train_loss1, train_accuracy1, _ = fit(run_id,
                                                              epoch, models[idx], train_datas[idx],
                                                              optimize=optimizers[idx], phase='testing'
                                                              )
                    schedulers[idx].step()

                    with open(log_file_paths[idx], 'a') as log_file:
                        log_file.write(f"{com} {train_loss1} {train_accuracy1}\n")

                n = 0
                m = 0.5
                model1s = [models[0], models[2], models[4]]
                model2s = [models[1], models[3], models[5]]
                communication2(n, m, 'fedfv', server_model, model1s, client_weights)

                communication2(n, m, 'fedfv', server_model, model2s,
                                         client_weights)
                models = [model1s[0], model2s[0], model1s[1], model2s[1], model1s[2], model2s[2]]

            _legacy_fusion(args, models, weight_predictors, train, query, output)
            avgacc = 0
            avgeer = 0
            for model, name, gallery, probe in zip(models, names, train, query):
                print(name, '->', name)
                folder = os.path.join(single_dir, f"{name}2{name}_best", "")
                test0(model, gallery, probe, folder)

        # DPFed-Palm
        if run_id == 3:
            set_seed(args.seed)
            num_classes = args.id_num
            weight1 = args.weight1
            weight2 = args.weight2
            names = MODALITIES
            train_set_files, test_set_files = train, query
            train_datas = paired_loaders(train, args.batch_size, args.num_workers)

            server_model = co3net(num_classes=num_classes).to(device)
            for _ in range(3):
                co3net(num_classes=num_classes)

            weight_predictor = SimpleWeightPredictor(input_dim=num_classes, hidden_dim=args.hidden_dim)
            weight_predictors = [copy.deepcopy(weight_predictor) for _ in PAIR_NAMES]

            models = [copy.deepcopy(server_model) for _ in names]
            optimizers = [torch.optim.Adam(model.parameters(), lr=args.lr) for model in models]
            schedulers = [lr_scheduler.StepLR(optimizer, step_size=args.redstep, gamma=0.8)
                          for optimizer in optimizers]
            client_weights = [1 / 3 for _ in PAIR_NAMES]
            criterion = nn.CrossEntropyLoss()
            con_criterion = SupConLoss(temperature=args.temp, base_temperature=args.temp)

            base_log_path = output / "logs"
            base_log_path.mkdir()
            log_file_paths = [base_log_path / f"training_log_client_{index}.txt" for index in range(len(names))]
            for log_file_path in log_file_paths:
                log_file_path.write_text(f"{method}\n{datetime.datetime.now()}\n", encoding="utf-8")
            single_dir = os.path.join(output, "single", "")

            def communication3(n, m, mode, server_model, models, client_weights):
                with torch.no_grad():


                    if mode.lower() == 'dpfed-palm':

                        print("m为", m)

                        for key in server_model.state_dict().keys():

                            if 'num_batches_tracked' in key:
                                server_model.state_dict()[key].data.copy_(models[0].state_dict()[key])

                            else:
                                temp = torch.zeros_like(server_model.state_dict()[key])
                                for client_idx in range(len(client_weights)):
                                    temp += client_weights[client_idx] * models[client_idx].state_dict()[key]
                                server_model.state_dict()[key].data.copy_(temp)


                        for client_idx in range(len(client_weights)):
                            for key in server_model.state_dict().keys():

                                if 'num_batches_tracked' in key:
                                    continue


                                new_param = (1 - m) * server_model.state_dict()[key] + m * \
                                            models[client_idx].state_dict()[key]
                                models[client_idx].state_dict()[key].data.copy_(new_param)





                return server_model, models
            class DPArcFaceLoss(nn.Module):
                def __init__(self, num_classes, feat_dim, s=64.0, m=0.5):
                    super().__init__()
                    self.num_classes = num_classes
                    self.feat_dim = feat_dim
                    self.s = s
                    self.m = m
                    self.cos_m = math.cos(m)
                    self.sin_m = math.sin(m)
                    self.th = math.cos(math.pi - m)
                    self.mm = math.sin(math.pi - m) * m
                    self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))
                    self.centers.data.uniform_(-1, 1).renorm_(2, 1, 1e-5).mul_(1e5)

                def forward(self, x, labels):
                    cos_theta = x
                    cos_theta = cos_theta.clamp(-1, 1)
                    cos_theta_2 = torch.pow(cos_theta, 2)
                    sin_theta_2 = 1 - cos_theta_2
                    sin_theta = torch.sqrt(sin_theta_2)
                    cos_theta_m = (cos_theta * self.cos_m - sin_theta * self.sin_m)
                    cos_theta_m = cos_theta_m.clamp(-1, 1)
                    theta = torch.acos(cos_theta)
                    k = (theta > self.th)
                    cos_theta_m[k] = cos_theta[k] - self.mm
                    index = torch.zeros_like(cos_theta, dtype=torch.bool)
                    index.scatter_(1, labels.view(-1, 1), True)
                    output = cos_theta * 1.0
                    output[index] = cos_theta_m[index]
                    output *= self.s
                    logpt = F.log_softmax(output, dim=1)
                    logpt = logpt.gather(1, labels.view(-1, 1))
                    logpt = logpt.view(-1)
                    pt = logpt.data.exp()

                    batch_size = x.size(0)
                    distmat = torch.pow(x, 2).sum(dim=1, keepdim=True).expand(batch_size, self.num_classes) + \
                              torch.pow(self.centers, 2).sum(dim=1, keepdim=True).expand(self.num_classes,
                                                                                         batch_size).t()
                    distmat.addmm_(x, self.centers.t(), beta=1, alpha=-2)
                    classes = torch.arange(self.num_classes, device=labels.device)
                    labels = labels.unsqueeze(1).expand(batch_size, self.num_classes)
                    mask = labels.eq(classes.expand(batch_size, self.num_classes))
                    dist = distmat * mask.float()
                    center_loss = dist.clamp(min=1e-12, max=1e+12).sum() / batch_size

                    loss = -1 * (1 - pt) * logpt + center_loss

                    return loss
            def fit11(run_id, epoch, model, data_loader, optimize=None, phase='training', k=1):
                if phase not in ['training', 'testing']:
                    raise TypeError('Invalid phase input!')

                model.train() if phase == 'training' else model.eval()
                device = next(model.parameters()).device

                running_loss = 0
                entro_loss = 0
                supcon_loss = 0
                arcFace_Loss = 0
                Triplet_loss = 0
                running_correct = 0

                # 获取训练前的模型权重，并设置为 requires_grad=True
                prev_weights = {name: param.clone().detach().requires_grad_(True) for name, param in
                                model.named_parameters()}

                for batch_id, (datas, target) in enumerate(data_loader):
                    data = datas[0].to(device)
                    data_con = datas[1].to(device)
                    target = target.to(device)

                    if phase == 'training':
                        optimize.zero_grad()
                        output, fe1 = model(data, target)

                        _, fe2 = model(data_con, target)
                        fe = torch.cat([fe1.unsqueeze(1), fe2.unsqueeze(1)], dim=1)
                    else:
                        with torch.no_grad():
                            output, fe1 = model(data, None)
                            _, fe2 = model(data_con, None)
                            fe = torch.cat([fe1.unsqueeze(1), fe2.unsqueeze(1)], dim=1)
                    labels = target.tolist()
                    by_label = {}
                    for index, label in enumerate(labels):
                        by_label.setdefault(label, []).append(index)
                    eligible = [index for index, label in enumerate(labels) if len(by_label[label]) > 1]
                    ce5 = fe1.new_zeros(())
                    if eligible and len(by_label) > 1:
                        anchor = random.choice(eligible)
                        positive = next(index for index in by_label[labels[anchor]] if index != anchor)
                        negative = next(index for index, label in enumerate(labels) if label != labels[anchor])
                        ce5 = F.triplet_margin_loss(fe1[anchor], fe1[positive], fe1[negative], margin=0.5)

                    ce = criterion(output, target)  # 交叉熵损失
                    ce2 = con_criterion(fe, target)  # 对比损失

                    batch_classes, local_labels = torch.unique(target, return_inverse=True)
                    ce6 = DPArcFaceLoss(num_classes=batch_classes.numel(), feat_dim=fe1.shape[1], s=64, m=0.5).to(device)
                    arc_loss = ce6(fe1, local_labels)
                    loss = weight1 * ce + weight2 * ce2 + arc_loss + ce5

                    loss = loss.mean()

                    running_loss += loss.data.cpu().numpy()
                    entro_loss += ce.data.cpu().numpy()
                    supcon_loss += ce2.data.cpu().numpy()
                    arcFace_Loss += arc_loss.detach().sum().item()
                    Triplet_loss += ce5.data.cpu().numpy()

                    preds = output.data.max(dim=1, keepdim=True)[1]
                    running_correct += preds.eq(target.data.view_as(preds)).cpu().sum().numpy()

                    # 反向传播和优化
                    if phase == 'training':
                        loss.backward()
                        optimize.step()

                # 获取训练后的模型权重
                current_weights = {name: param for name, param in model.named_parameters()}

                # 计算权重差异 delta_theta
                # 计算时仍然可以计算梯度，因为 prev_weights 和 current_weights 都设置了 requires_grad=True
                delta_theta = {key: current_weights[key] - prev_weights[key] for key in current_weights.keys()}

                total = len(data_loader.dataset)
                loss = running_loss / total
                entroloss = entro_loss / total
                supconloss = supcon_loss / total
                arcFaceLoss = arcFace_Loss / total
                Tripletloss = Triplet_loss / total
                accuracy = (100.0 * running_correct) / total

                if epoch % 1 == 0 and phase == 'testing' and k == 1:
                    print(
                        f'Epoch {epoch}: \t{phase} loss is \t{loss:.5f}, Entropy_loss is \t{entroloss:.5f}, SupCon_loss is \t{supconloss:.5f}, arcFace_Loss is \t{arcFaceLoss:.5f}, Triplet_loss is \t{Tripletloss:.5f}; Accuracy is \t{running_correct}/{total} \t{accuracy:.3f}%')

                return loss, accuracy, delta_theta
            def testhjn(model, gallery_file, query_file, path_rst):
                global avgeer, avgacc

                print('Start Testing!')

                ### Calculate EER

                path_hard = os.path.join(path_rst, 'rank1_hard')

                trainset = MyDataset(txt=gallery_file, transforms=None, train=True)
                testset = MyDataset(txt=query_file, transforms=None, train=False)

                batch_size = 512

                data_loader_train = DataLoader(dataset=trainset, batch_size=batch_size, num_workers=args.num_workers)
                data_loader_test = DataLoader(dataset=testset, batch_size=batch_size, num_workers=args.num_workers)

                fileDB_train, _ = _read_list(Path(gallery_file))
                fileDB_test, _ = _read_list(Path(query_file))

                # output dir
                if not os.path.exists(path_rst):
                    os.makedirs(path_rst)

                if not os.path.exists(path_hard):
                    os.makedirs(path_hard)

                net = model

                device = next(net.parameters()).device
                net.eval()

                # feature extraction:

                featDB_train = []
                iddb_train = []

                for batch_id, (datas, target) in enumerate(data_loader_train):

                    data = datas[0]

                    data = data.to(device)
                    target = target.to(device)

                    codes = net.getFeatureCode(data)
                    codes = codes.cpu().detach().numpy()
                    y = target.cpu().detach().numpy()

                    if batch_id == 0:
                        featDB_train = codes
                        iddb_train = y
                    else:
                        featDB_train = np.concatenate((featDB_train, codes), axis=0)
                        iddb_train = np.concatenate((iddb_train, y))

                featDB_test = []
                iddb_test = []

                for batch_id, (datas, target) in enumerate(data_loader_test):

                    data = datas[0]
                    data = data.to(device)
                    target = target.to(device)

                    codes = net.getFeatureCode(data)

                    codes = codes.cpu().detach().numpy()
                    y = target.cpu().detach().numpy()

                    if batch_id == 0:
                        featDB_test = codes
                        iddb_test = y
                    else:
                        featDB_test = np.concatenate((featDB_test, codes), axis=0)
                        iddb_test = np.concatenate((iddb_test, y))

                # 获取gallery和query的样本数量
                ntest = featDB_test.shape[0]
                ntrain = featDB_train.shape[0]

                # 构建二维距离矩阵（避免自身匹配问题）
                l = []  # intra-class or inter-class matching
                dis_matrix = np.full((ntest, ntrain), np.inf)

                for i in range(ntest):
                    feat1 = featDB_test[i]

                    for j in range(ntrain):
                        # 同一文件时，避免样本与自身匹配
                        if gallery_file == query_file and fileDB_test[i] == fileDB_train[j]:
                            continue

                        feat2 = featDB_train[j]

                        cosdis = np.dot(feat1, feat2)
                        dis = np.arccos(np.clip(cosdis, -1, 1)) / np.pi

                        dis_matrix[i, j] = dis

                        if iddb_test[i] == iddb_train[j]:
                            l.append(1)
                        else:
                            l.append(-1)

                # 将有效配对的距离展平为列表（用于EER计算）
                s = dis_matrix[np.isfinite(dis_matrix)].tolist()

                if not os.path.exists(path_rst + 'veriEER'):
                    os.makedirs(path_rst + 'veriEER')
                if not os.path.exists(path_rst + 'veriEER/rank1_hard/'):
                    os.makedirs(path_rst + 'veriEER/rank1_hard/')
                with open(path_rst + 'veriEER/scores_VeriEER.txt', 'w') as f:
                    for i in range(len(s)):
                        score = str(s[i])
                        label = str(l[i])
                        f.write(score + ' ' + label + '\n')

                sys.stdout.flush()

                def calculate_rank1_accuracy(iddb_test, iddb_train, fileDB_test, fileDB_train, dis_matrix, ntest, ntrain,
                                             path_rst, gallery_file, query_file):
                    global avgacc
                    corr = 0
                    for i in range(ntest):
                        probeID = iddb_test[i]

                        dis = dis_matrix[i, :]

                        idx = np.argmin(dis)

                        galleryID = iddb_train[idx]

                        if probeID == galleryID:
                            corr += 1
                    rankacc = corr / ntest * 100
                    avgacc = avgacc + rankacc
                    print('rank-1 acc: %.3f%%' % rankacc)

                calculate_rank1_accuracy(iddb_test, iddb_train, fileDB_test, fileDB_train, dis_matrix, ntest, ntrain, path_rst, gallery_file, query_file)

                print('平均eer为', avgeer, '平均acc为', avgacc)

            avgacc = 0
            avgeer = 0
            bestacc = 0
            bestavgacc = 0
            bestm = 0
            print('tip')
            for com in range(args.com):
                print(f"\nCommunication Round {com + 1}/{args.com}")

                # 1. 客户端本地训练
                for idx in range(6):
                    print(com, names[idx])
                    for epoch in range(args.epoch_num):
                        train_loss, train_accuracy, _ = fit11(run_id,
                                                            epoch, models[idx], train_datas[idx],
                                                            optimize=optimizers[idx], phase='training'
                                                            )
                        train_loss1, train_accuracy1, _ = fit11(run_id,
                                                              epoch, models[idx], train_datas[idx],
                                                              optimize=optimizers[idx], phase='testing'
                                                              )
                    schedulers[idx].step()

                    with open(log_file_paths[idx], 'a') as log_file:
                        log_file.write(f"{com} {train_loss1} {train_accuracy1}\n")


                if com < 97:
                    n = 0
                    m = 0
                    model1s = [models[0], models[2], models[4]]
                    model2s = [models[1], models[3], models[5]]
                    communication3(n, m, 'DPFed-Palm', server_model, model1s, client_weights)

                    communication3(n, m, 'DPFed-Palm', server_model, model2s,
                                             client_weights)
                    models = [model1s[0], model2s[0], model1s[1], model2s[1], model1s[2], model2s[2]]
                else:
                    n = 0

                    bestm_this_round = 0
                    bestacc_this_round = 0

                    for m in np.arange(0, 1.1, 0.1):
                        print('当前m', m)

                        candidate_models = copy.deepcopy(models)
                        mmdoels1 = candidate_models[::2]
                        mmdoels2 = candidate_models[1::2]
                        communication3(n, m, 'DPFed-Palm', server_model, mmdoels1, client_weights)

                        communication3(n, m, 'DPFed-Palm', server_model, mmdoels2,
                                                 client_weights)

                        modelshjn = [mmdoels1[0], mmdoels2[0], mmdoels1[1], mmdoels2[1], mmdoels1[2], mmdoels2[2]]

                        avgacc = 0
                        avgeer = 0


                        for model_id in [0, 2, 4]:
                            for target_id in [0, 2, 4]:
                                print(names[model_id], '->', names[target_id])
                                path_rst = single_dir + names[model_id] + '2' + names[target_id] + '_best/'
                                testhjn(modelshjn[model_id], train_set_files[target_id], train_set_files[target_id],
                                        path_rst)


                        for model_id in [1, 3, 5]:
                            for target_id in [1, 3, 5]:
                                print(names[model_id], '->', names[target_id])
                                path_rst = single_dir + names[model_id] + '2' + names[target_id] + '_best/'
                                testhjn(modelshjn[model_id], train_set_files[target_id], train_set_files[target_id],
                                        path_rst)


                        current_acc = avgacc / 18

                        if current_acc > bestacc_this_round:
                            bestacc_this_round = current_acc
                            bestm_this_round = m

                    print(f'本轮最佳m = {bestm_this_round}, 准确率 = {bestacc_this_round:.4f}%')

                    model1s = [models[0], models[2], models[4]]
                    model2s = [models[1], models[3], models[5]]
                    n = 0
                    m = bestm_this_round
                    communication3(n, m, 'DPFed-Palm', server_model, model1s, client_weights)

                    communication3(n, m, 'DPFed-Palm', server_model, model2s,
                                             client_weights)
                    models = [model1s[0], model2s[0], model1s[1], model2s[1], model1s[2], model2s[2]]

            _legacy_fusion(args, models, weight_predictors, train, query, output)
            avgacc = 0
            avgeer = 0
            for model, name, gallery, probe in zip(models, names, train, query):
                print(name, '->', name)
                folder = os.path.join(single_dir, f"{name}2{name}_best", "")
                test0(model, gallery, probe, folder)

        # w/o FL
        if run_id == 4:
            set_seed(args.seed)
            num_classes = args.id_num
            weight1 = args.weight1
            weight2 = args.weight2
            names = MODALITIES
            train_set_files, test_set_files = train, query
            train_datas = paired_loaders(train, args.batch_size, args.num_workers)

            server_model = co3net(num_classes=num_classes).to(device)
            for _ in range(3):
                co3net(num_classes=num_classes)

            weight_predictor = SimpleWeightPredictor(input_dim=num_classes, hidden_dim=args.hidden_dim)
            weight_predictors = [copy.deepcopy(weight_predictor) for _ in PAIR_NAMES]

            models = [copy.deepcopy(server_model) for _ in names]
            optimizers = [torch.optim.Adam(model.parameters(), lr=args.lr) for model in models]
            schedulers = [lr_scheduler.StepLR(optimizer, step_size=args.redstep, gamma=0.8)
                          for optimizer in optimizers]
            client_weights = [1 / 3 for _ in PAIR_NAMES]
            criterion = nn.CrossEntropyLoss()
            con_criterion = SupConLoss(temperature=args.temp, base_temperature=args.temp)

            base_log_path = output / "logs"
            base_log_path.mkdir()
            log_file_paths = [base_log_path / f"training_log_client_{index}.txt" for index in range(len(names))]
            for log_file_path in log_file_paths:
                log_file_path.write_text(f"{method}\n{datetime.datetime.now()}\n", encoding="utf-8")
            single_dir = os.path.join(output, "single", "")

            print('无联邦')
            for com in range(args.com):
                print(f"\nCommunication Round {com + 1}/{args.com}")


                for idx in range(6):
                    print(com, names[idx])
                    for epoch in range(args.epoch_num):
                        train_loss, train_accuracy, _ = fit(run_id,
                                                            epoch, models[idx], train_datas[idx],
                                                            optimize=optimizers[idx], phase='training'
                                                            )
                        train_loss1, train_accuracy1, _ = fit(run_id,
                                                              epoch, models[idx], train_datas[idx],
                                                              optimize=optimizers[idx], phase='testing'
                                                              )
                    schedulers[idx].step()

                    with open(log_file_paths[idx], 'a') as log_file:
                        log_file.write(f"{com} {train_loss1} {train_accuracy1}\n")

                n = 0
                m = 0
                model1s = [models[0], models[2], models[4]]
                model2s = [models[1], models[3], models[5]]

                models = [model1s[0], model2s[0], model1s[1], model2s[1], model1s[2], model2s[2]]


            for model in models:
                model.eval()
                for param in model.parameters():
                    param.requires_grad = False

            _legacy_fusion(args, models, weight_predictors, train, query, output)
            avgacc = 0
            avgeer = 0
            for model, name, gallery, probe in zip(models, names, train, query):
                print(name, '->', name)
                folder = os.path.join(single_dir, f"{name}2{name}_best", "")
                test0(model, gallery, probe, folder)

        # fedavg
        if run_id == 5:
            set_seed(args.seed)
            num_classes = args.id_num
            weight1 = args.weight1
            weight2 = args.weight2
            names = MODALITIES
            train_set_files, test_set_files = train, query
            train_datas = paired_loaders(train, args.batch_size, args.num_workers)

            server_model = co3net(num_classes=num_classes).to(device)
            for _ in range(3):
                co3net(num_classes=num_classes)

            weight_predictor = SimpleWeightPredictor(input_dim=num_classes, hidden_dim=args.hidden_dim)
            weight_predictors = [copy.deepcopy(weight_predictor) for _ in PAIR_NAMES]

            models = [copy.deepcopy(server_model) for _ in names]
            optimizers = [torch.optim.Adam(model.parameters(), lr=args.lr) for model in models]
            schedulers = [lr_scheduler.StepLR(optimizer, step_size=args.redstep, gamma=0.8)
                          for optimizer in optimizers]
            client_weights = [1 / 3 for _ in PAIR_NAMES]
            criterion = nn.CrossEntropyLoss()
            con_criterion = SupConLoss(temperature=args.temp, base_temperature=args.temp)

            base_log_path = output / "logs"
            base_log_path.mkdir()
            log_file_paths = [base_log_path / f"training_log_client_{index}.txt" for index in range(len(names))]
            for log_file_path in log_file_paths:
                log_file_path.write_text(f"{method}\n{datetime.datetime.now()}\n", encoding="utf-8")
            single_dir = os.path.join(output, "single", "")

            print('fedavg')
            for com in range(args.com):
                print(f"\nCommunication Round {com + 1}/{args.com}")


                for idx in range(6):
                    print(com, names[idx])
                    for epoch in range(args.epoch_num):
                        train_loss, train_accuracy, _ = fit(run_id,
                                                            epoch, models[idx], train_datas[idx],
                                                            optimize=optimizers[idx], phase='training'
                                                            )
                        train_loss1, train_accuracy1, _ = fit(run_id,
                                                              epoch, models[idx], train_datas[idx],
                                                              optimize=optimizers[idx], phase='testing'
                                                              )
                    schedulers[idx].step()

                    with open(log_file_paths[idx], 'a') as log_file:
                        log_file.write(f"{com} {train_loss1} {train_accuracy1}\n")

                n = 0
                m = 0
                model1s = [models[0], models[2], models[4]]
                model2s = [models[1], models[3], models[5]]
                communication2(n, m, 'fedavg', server_model, model1s, client_weights)

                communication2(n, m, 'fedavg', server_model, model2s,
                                         client_weights)
                models = [model1s[0], model2s[0], model1s[1], model2s[1], model1s[2], model2s[2]]


            model_save_path = checkpoints

            for i in range(6):
                model_filename = f"{names[i]}_federated_model.pth"
                model_save_file = os.path.join(model_save_path, model_filename)
                torch.save(models[i].state_dict(), model_save_file)
                print(f"已保存模型 {names[i]} 权重到: {model_save_file}")

            print("所有模型权重保存完成！\n")

            _legacy_fusion(args, models, weight_predictors, train, query, output)
            avgacc = 0
            avgeer = 0
            for model, name, gallery, probe in zip(models, names, train, query):
                print(name, '->', name)
                folder = os.path.join(single_dir, f"{name}2{name}_best", "")
                test0(model, gallery, probe, folder)

        # fedprox
        if run_id == 6:
            set_seed(args.seed)
            num_classes = args.id_num
            weight1 = args.weight1
            weight2 = args.weight2
            names = MODALITIES
            train_set_files, test_set_files = train, query
            train_datas = paired_loaders(train, args.batch_size, args.num_workers)

            server_model = co3net(num_classes=num_classes).to(device)
            for _ in range(3):
                co3net(num_classes=num_classes)

            weight_predictor = SimpleWeightPredictor(input_dim=num_classes, hidden_dim=args.hidden_dim)
            weight_predictors = [copy.deepcopy(weight_predictor) for _ in PAIR_NAMES]

            models = [copy.deepcopy(server_model) for _ in names]
            optimizers = [torch.optim.Adam(model.parameters(), lr=args.lr) for model in models]
            schedulers = [lr_scheduler.StepLR(optimizer, step_size=args.redstep, gamma=0.8)
                          for optimizer in optimizers]
            client_weights = [1 / 3 for _ in PAIR_NAMES]
            criterion = nn.CrossEntropyLoss()
            con_criterion = SupConLoss(temperature=args.temp, base_temperature=args.temp)

            base_log_path = output / "logs"
            base_log_path.mkdir()
            log_file_paths = [base_log_path / f"training_log_client_{index}.txt" for index in range(len(names))]
            for log_file_path in log_file_paths:
                log_file_path.write_text(f"{method}\n{datetime.datetime.now()}\n", encoding="utf-8")
            single_dir = os.path.join(output, "single", "")

            print('fedprox')
            for com in range(args.com):
                print(f"\nCommunication Round {com + 1}/{args.com}")

                # 1. 客户端本地训练
                for idx in range(6):
                    print(com, names[idx])
                    for epoch in range(args.epoch_num):
                        train_loss, train_accuracy, _ = fit(run_id,
                                                            epoch, models[idx], train_datas[idx],
                                                            optimize=optimizers[idx], phase='training'
                                                            )
                        train_loss1, train_accuracy1, _ = fit(run_id,
                                                              epoch, models[idx], train_datas[idx],
                                                              optimize=optimizers[idx], phase='testing'
                                                              )
                    schedulers[idx].step()

                    with open(log_file_paths[idx], 'a') as log_file:
                        log_file.write(f"{com} {train_loss1} {train_accuracy1}\n")

                n = 0
                m = 0
                model1s = [models[0], models[2], models[4]]
                model2s = [models[1], models[3], models[5]]
                communication2(n, m, 'fedprox', server_model, model1s, client_weights)

                communication2(n, m, 'fedprox', server_model, model2s,
                                         client_weights)
                models = [model1s[0], model2s[0], model1s[1], model2s[1], model1s[2], model2s[2]]


            for model in models:
                model.eval()
                for param in model.parameters():
                    param.requires_grad = False

            _legacy_fusion(args, models, weight_predictors, train, query, output)
            avgacc = 0
            avgeer = 0
            for model, name, gallery, probe in zip(models, names, train, query):
                print(name, '->', name)
                folder = os.path.join(single_dir, f"{name}2{name}_best", "")
                test0(model, gallery, probe, folder)

        # fedper
        if run_id == 7:
            set_seed(args.seed)
            num_classes = args.id_num
            weight1 = args.weight1
            weight2 = args.weight2
            names = MODALITIES
            train_set_files, test_set_files = train, query
            train_datas = paired_loaders(train, args.batch_size, args.num_workers)

            server_model = co3net(num_classes=num_classes).to(device)
            for _ in range(3):
                co3net(num_classes=num_classes)

            weight_predictor = SimpleWeightPredictor(input_dim=num_classes, hidden_dim=args.hidden_dim)
            weight_predictors = [copy.deepcopy(weight_predictor) for _ in PAIR_NAMES]

            models = [copy.deepcopy(server_model) for _ in names]
            optimizers = [torch.optim.Adam(model.parameters(), lr=args.lr) for model in models]
            schedulers = [lr_scheduler.StepLR(optimizer, step_size=args.redstep, gamma=0.8)
                          for optimizer in optimizers]
            client_weights = [1 / 3 for _ in PAIR_NAMES]
            criterion = nn.CrossEntropyLoss()
            con_criterion = SupConLoss(temperature=args.temp, base_temperature=args.temp)

            base_log_path = output / "logs"
            base_log_path.mkdir()
            log_file_paths = [base_log_path / f"training_log_client_{index}.txt" for index in range(len(names))]
            for log_file_path in log_file_paths:
                log_file_path.write_text(f"{method}\n{datetime.datetime.now()}\n", encoding="utf-8")
            single_dir = os.path.join(output, "single", "")

            print('fedper')
            for com in range(args.com):
                print(f"\nCommunication Round {com + 1}/{args.com}")

                # 1. 客户端本地训练
                for idx in range(6):
                    print(com, names[idx])
                    for epoch in range(args.epoch_num):
                        train_loss, train_accuracy, _ = fit(run_id,
                                                            epoch, models[idx], train_datas[idx],
                                                            optimize=optimizers[idx], phase='training'
                                                            )
                        train_loss1, train_accuracy1, _ = fit(run_id,
                                                              epoch, models[idx], train_datas[idx],
                                                              optimize=optimizers[idx], phase='testing'
                                                              )
                    schedulers[idx].step()

                    with open(log_file_paths[idx], 'a') as log_file:
                        log_file.write(f"{com} {train_loss1} {train_accuracy1}\n")

                n = 0
                m = 0
                model1s = [models[0], models[2], models[4]]
                model2s = [models[1], models[3], models[5]]
                communication2(n, m, 'fedper', server_model, model1s, client_weights)

                communication2(n, m, 'fedper', server_model, model2s,
                                         client_weights)
                models = [model1s[0], model2s[0], model1s[1], model2s[1], model1s[2], model2s[2]]

            _legacy_fusion(args, models, weight_predictors, train, query, output)
            avgacc = 0
            avgeer = 0
            for model, name, gallery, probe in zip(models, names, train, query):
                print(name, '->', name)
                folder = os.path.join(single_dir, f"{name}2{name}_best", "")
                test0(model, gallery, probe, folder)

        # psfed_palm
        if run_id == 8:
            _fit_psfed_palm(args, train, query, output, checkpoints, device)
        # fedpalm
        if run_id == 9:
            cudnn_flags = {"enabled": torch.backends.cudnn.enabled, "benchmark": torch.backends.cudnn.benchmark,
                           "deterministic": torch.backends.cudnn.deterministic}
            set_seed(args.seed)
            directories = [checkpoints / "Group1", checkpoints / "Group2"]
            for group, directory in enumerate(directories):
                directory.mkdir()
                _fit_fedpalm_group(args, group, train, query, output, directory, device)

            with torch.backends.cudnn.flags(**cudnn_flags):
                _seed_fusion(args.seed)
                clients, anchors = _load_fedpalm_fusion_models(args, directories, device)
                predictors = [SimpleWeightPredictor(args.id_num, hidden_dim=args.hidden_dim) for _ in PAIR_NAMES]
                _run_fusion(args, clients, anchors, predictors, train, query, output, device)
