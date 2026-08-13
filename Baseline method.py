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
from sklearn.metrics import auc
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
from models import MyDataset
from models.ccnet import ccnet as co3net
from loss import (
    ArcFaceLoss, CenterLoss, SimplifiedSupConLoss,
    SupConLoss, UncertaintyWeighting
)
from MetaFuse import (
    SimpleWeightPredictor, test_with_weight_network, train_weight_network
)
from XAnchor import fit_enhanced1
parser = argparse.ArgumentParser(
    description="Fed-XCal"
)

parser.add_argument("--batch_size", type=int, default=512)
parser.add_argument("--epoch_num", type=int, default=3)
parser.add_argument("--com", type=int, default=100)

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

parser.add_argument("--id_num", type=int, default=1300)
parser.add_argument("--gpu_id", type=str, default='1')
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--model_save_dir", type=str, default="./Results/Saved models/")
args = parser.parse_args()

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

        print(f"ROC数据已保存到: {save_dir}")
        print(f"  - JSON文件: {json_file}")
        print(f"  - TXT文件: {txt_file}")
        print(f"  - ROC图片: {img_file}")
        print(f"  - AUC: {roc_auc:.6f}")

        return roc_auc

    except Exception as e:
        print(f"保存ROC数据时出错: {e}")
        return None
def test0(model, gallery_file, query_file, path_rst, roc_save_dir=None, test_name="test0"):
    global avgeer, avgacc
    # finished training
    # torch.save(net.state_dict(), 'net_params.pth')
    # torch.save(net, 'net.pkl')

    # print('Finished Trainning')
    # print('the best training acc is: ', bestacc, '%')
    print('Start Testing!')
    print('%s' % (time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())))

    ### Calculate EER

    # path_rst = './Tongji2others/Tongji2IITD/rst_test/'
    # if not os.path.exists(path_rst):
    #     os.makedirs(path_rst)

    path_hard = os.path.join(path_rst, 'rank1_hard')

    # train_set_file = './data/train_IITD.txt'
    # test_set_file = './data/test_IITD.txt'

    trainset = MyDataset(txt=gallery_file, transforms=None, train=True)
    testset = MyDataset(txt=query_file, transforms=None, train=False)

    batch_size = 512  # 128

    data_loader_train = DataLoader(dataset=trainset, batch_size=batch_size, num_workers=2)
    data_loader_test = DataLoader(dataset=testset, batch_size=batch_size, num_workers=2)

    fileDB_train = getFileNames(gallery_file)
    fileDB_test = getFileNames(query_file)

    # output dir
    if not os.path.exists(path_rst):
        os.makedirs(path_rst)

    if not os.path.exists(path_hard):
        os.makedirs(path_hard)

    # num_classes = 600  # IITD: 460    KTU: 145    Tongji: 600    REST: 358    XJTU: 200
    net = model

    # device = torch.device("cuda")
    net.cuda()
    net.eval()

    # feature extraction:

    featDB_train = []
    iddb_train = []

    for batch_id, (datas, target) in enumerate(data_loader_train):
        # break

        data = datas[0]

        data = data.cuda()
        target = target.cuda()

        codes = net.getFeatureCode(data)
        codes = codes.cpu().detach().numpy()
        y = target.cpu().detach().numpy()

        if batch_id == 0:
            featDB_train = codes
            iddb_train = y
        else:
            featDB_train = np.concatenate((featDB_train, codes), axis=0)
            iddb_train = np.concatenate((iddb_train, y))

    print('completed feature extraction for training set.')
    print('featDB_train.shape: ', featDB_train.shape)

    classNumel = len(set(iddb_train))
    num_training_samples = featDB_train.shape[0]
    # assert num_training_samples % classNumel == 0
    trainNum = num_training_samples // classNumel
    print('[classNumel, imgs/class]: ', classNumel, trainNum)
    print('\n')

    featDB_test = []
    iddb_test = []

    print('Start Test Feature Extraction.')
    for batch_id, (datas, target) in enumerate(data_loader_test):

        data = datas[0]
        data = data.cuda()
        target = target.cuda()

        codes = net.getFeatureCode(data)

        codes = codes.cpu().detach().numpy()
        y = target.cpu().detach().numpy()

        if batch_id == 0:
            featDB_test = codes
            iddb_test = y
        else:
            featDB_test = np.concatenate((featDB_test, codes), axis=0)
            iddb_test = np.concatenate((iddb_test, y))

    '''
    print('completed feature extraction for test set.')
    print('featDB_test.shape: ', featDB_test.shape)

    print('\nfeature extraction done!')
    print('\n\n')

    print('start feature matching ...\n')

    print('Verification EER of the test set ...')

    print('Start EER for Train-Test Set ! Its wrong? \n')
    '''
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

            if iddb_test[i] == iddb_train[j]:  # same palm
                l.append(1)
            else:
                l.append(-1)

    if not os.path.exists(path_rst + 'veriEER'):
        os.makedirs(path_rst + 'veriEER')
    if not os.path.exists(path_rst + 'veriEER/rank1_hard/'):
        os.makedirs(path_rst + 'veriEER/rank1_hard/')
    # print(s)
    with open(path_rst + 'veriEER/scores_VeriEER.txt', 'w') as f:
        for i in range(len(s)):
            score = str(s[i])
            label = str(l[i])
            f.write(score + ' ' + label + '\n')

    sys.stdout.flush()

    def getGI(pathScore, surname):
        # 处理文件路径
        pathIn = os.path.dirname(pathScore)
        scorename = os.path.basename(pathScore)

        print('\n')
        print('pathIn: ', pathIn)
        print('scorename: ', scorename)
        print('surname:', surname)

        print('start to load matching scores ...\n')

        # 准备输出文件夹
        pathOut = os.path.join(pathIn, surname)
        if os.path.exists(pathOut) == False:
            os.makedirs(pathOut)

        # 从.txt文件加载分数 第一列是分数，第二列是标签（1为genuine，-1为impostor）
        scores = np.loadtxt(pathScore)
        # print(scores)
        if scores.size == 0 or scores.ndim == 1:
            print(f"Warning: {pathScore} is empty or contains unexpected data.")
            # 这里可以处理错误情况，例如返回一个默认值或抛出异常
        else:
            inscore = scores[scores[:, 1] == 1, 0]  # genuine分数的集合
        # genuine label == 1, impostor label == -1
        # scores[matching score, label]
        # 根据标签将分数分为两组
        inscore = scores[scores[:, 1] == 1, 0]  # genuine分数的集合
        # print(inscore)
        outscore = scores[scores[:, 1] == -1, 0]  # impostor分数的集合
        # print(outscore)
        # print(inscore)
        # print(outscore)
        # 假设inscore和outscore是已经加载的分数数据，分别代表真实匹配和假冒匹配的分数
        # 打印两组分数的统计信息
        '''
        print('inner  (min, max, mean, std): [%f, %f] [%f +- %f]' % (
        inscore.min(), inscore.max(), inscore.mean(), inscore.std()))
        print('outer (min, max, mean, std): [%f, %f] [%f +- %f]' % (
        outscore.min(), outscore.max(), outscore.mean(), outscore.std()))
        # 通知用户分数加载完成，准备绘制直方图
        print('scores loading done! start to plot histograms ...')
        '''
        # 找出两组分数的最大值和最小值
        maxvin = np.max(inscore)
        minvin = np.min(inscore)
        # print(maxvin)
        maxvo = np.max(outscore)
        minvo = np.min(outscore)
        # print(maxvo)

        # 计算两组分数的平均值和标准差
        meanvin = np.mean(inscore)
        stdvin = np.std(inscore)

        meanvo = np.mean(outscore)
        stdvo = np.std(outscore)

        # 设置直方图的样本数（即直方图的条数）
        samples = 100

        # 将两组分数归一化到0到samples的范围内
        inscore = (inscore - minvin) / (maxvin - minvin) * samples  # 0~samples 真实匹配分数的归一化
        outscore = (outscore - minvo) / (maxvo - minvo) * samples  # 0~samples 假冒匹配分数的归一化

        # 初始化两个数组来存储直方图的数据
        histin = np.zeros((samples + 1, 1), dtype='int32')  # 真实匹配分数的直方图
        histo = np.zeros((samples + 1, 1), dtype='int32')  # 假冒匹配分数的直方图

        # 将这两个二维数组转换为一维数组
        histin = histin[:, 0]
        histo = histo[:, 0]

        # 0-100
        # 遍历归一化后的分数，统计每个分数区间内的次数
        for i in inscore:
            i = int(round(i))  # 将分数四舍五入到最近的整数，作为直方图的索引
            histin[i] += 1  # 更新真实匹配分数的直方图
        for i in outscore:
            i = int(round(i))
            histo[i] += 1  # 更新假冒匹配分数的直方图
        # 将直方图的数据转换为百分比形式
        histin = np.array(histin)
        histo = np.array(histo)

        sumtmp = np.sum(histin)
        histin = histin / sumtmp * 100

        sumtmp = np.sum(histo)
        histo = histo / sumtmp * 100
        # 使用matplotlib绘制直方图
        plt.figure(1)
        # 绘制假冒匹配分数的直方图（红色）
        plt.plot(np.linspace(0, 1, samples + 1) * (maxvo - minvo) + minvo, histo, 'r', label='Impostor')
        # 绘制真实匹配分数的直方图（蓝色）
        plt.plot(np.linspace(0, 1, samples + 1) * (maxvin - minvin) + minvin, histin, 'b', label='Genuine')
        # 添加图例、坐标轴标签和网格
        plt.legend(loc='upper right', fontsize=13)
        plt.xlabel('Matching Score', fontsize=13)
        plt.ylabel('Percentage (%)', fontsize=13)
        # plt.xscale('log')
        plt.ylim([0, 1.2 * np.max([histin.max(), histo.max()])])  # 设置y轴的上限为最大值的1.2倍
        plt.grid(True)
        # 保存图表到指定路径
        plt.savefig(os.path.join(pathOut, 'GI_curve.png'))
        # plt.show()

        with open(os.path.join(pathOut, 'matching_score_distr.txt'), 'w') as f:
            # 写入文件标题行
            f.writelines('[min, max] [mean +- std]\n')
            # 写入内部匹配（可能指同类匹配或真实匹配）的分数分布统计信息
            f.writelines('inner: [%.10f, %.10f] [%.10f +- %.10f]\n' % (minvin, maxvin, meanvin, stdvin))
            # 写入外部匹配（可能指异类匹配或假冒匹配）的分数分布统计信息
            f.writelines('outer: [%.10f, %.10f] [%.10f +- %.10f]\n' % (minvo, maxvo, meanvo, stdvo))
            f.writelines('number of genuine matching:  %d\n' % inscore.shape)
            f.writelines('number of impostor matching: %d\n' % outscore.shape)

        # 使用numpy的linspace函数生成一系列等间距的点，用于后续的直方图表示
        xin = np.linspace(0, 1, samples + 1) * (maxvin - minvin) + minvin
        xo = np.linspace(0, 1, samples + 1) * (maxvo - minvo) + minvo

        with open(os.path.join(pathOut, 'matching_hist.txt'), 'w') as f:
            # 遍历之前生成的等间距点，并写入对应的直方图数据
            # 这里假设histin和histo分别是内部匹配和外部匹配的直方图计数
            for i in range(samples + 1):
                f.writelines('%.4f %.4f %.4f %.4f\n' % (xin[i], histin[i], xo[i], histo[i]))

        print('done!\n')
        # 检查命令行参数

    if len(sys.argv) < 3:
        print('getEER.py: input args error! using default ...')
        pathScore = path_rst + 'veriEER/scores_VeriEER.txt'  # 默认分数文件路径
        surname = 'scores_VeriEER'  # 默认结果文件夹名称
    else:
        pathScore = sys.argv[1]  # 命令行输入的第一个参数
        surname = sys.argv[2]  # 命令行输入的第二个参数

        # 调用getGI函数
    getGI(pathScore, surname)

    # os.system('python ./getGI.py' + '  ' + path_rst + 'veriEER/scores_VeriEER.txt scores_VeriEER')
    def getEER(pathScore, surname):
        global avgeer, avgacc
        pathIn = os.path.dirname(pathScore)
        scorename = os.path.basename(pathScore)
        '''
        print('pathIn: ', pathIn)
        print('scorename: ', scorename)
        print('surname:', surname)

        print('start to load matching scores ...')
        '''
        pathOut = os.path.join(pathIn, surname)
        if os.path.exists(pathOut) == False:
            os.makedirs(pathOut)

        scores = np.loadtxt(pathScore)

        inscore = scores[scores[:, 1] == 1, 0]
        outscore = scores[scores[:, 1] == -1, 0]

        print('scores loading done!\n')

        print('start to calculate EER ...')
        start = time.time()

        print('numbers of inner & outer matching:')
        print(inscore.shape, outscore.shape)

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
        pdf.close()

        print('done')

    if len(sys.argv) < 3:
        print('getEER.py: input args error! using default ...')
        pathScore = path_rst + 'veriEER/scores_VeriEER.txt'  # 默认分数文件路径
        surname = 'scores_VeriEER'  # 默认结果文件夹名称
    else:
        pathScore = sys.argv[1]
        surname = sys.argv[2]

    getEER(pathScore, surname)

    # 保存ROC数据和绘制ROC曲线
    if roc_save_dir is not None:
        save_roc_data_and_plot(s, l, roc_save_dir, test_name)

    # os.system('python ./getEER.py' + '  ' + path_rst + 'veriEER/scores_VeriEER.txt scores_VeriEER')

    # 调用getGI.py脚本
    # subprocess.run(['python', './getGI.py', f'{path_rst}veriEER/scores_VeriEER.txt', 'scores_VeriEER'])
    # 类似地，调用getEER.py脚本
    # subprocess.run(['python', './getEER.py', f'{path_rst}veriEER/scores_VeriEER.txt', 'scores_VeriEER'])

    print('\n------------------')
    print('Rank-1 acc of the test set...')
    # rank-1 acc
    '''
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
        else:
            testname = fileDB_test[i]
            trainname = fileDB_train[idx]
            # store similar inter-class samples
            im_test = cv.imread(testname)
            im_train = cv.imread(trainname)
            img = np.concatenate((im_test, im_train), axis=1)
            cv.imwrite(path_rst + 'veriEER/rank1_hard/%6.4f_%s_%s.png' % (
                np.min(dis[:]), testname[-13:-4], trainname[-13:-4]), img)

    rankacc = corr / ntest * 100
    avgacc = avgacc + rankacc
    print('rank-1 acc: %.3f%%' % rankacc)
    print('-----------')
    '''

    def calculate_rank1_accuracy(iddb_test, iddb_train, fileDB_test, fileDB_train, s, ntest, ntrain, path_rst):
        global avgacc  # 声明要修改的全局变量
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
            '''    
            else:
                testname = fileDB_test[i]
                trainname = fileDB_train[idx]
                # store similar inter-class samples
                im_test = cv.imread(testname)
                im_train = cv.imread(trainname)
                img = np.concatenate((im_test, im_train), axis=1)
                cv.imwrite(path_rst + 'veriEER/rank1_hard/%6.4f_%s_%s.png' % (
                    np.min(dis[:]), testname[-13:-4], trainname[-13:-4]), img)
            '''
        rankacc = corr / ntest * 100
        avgacc = avgacc + rankacc
        print('rank-1 acc: %.3f%%' % rankacc)
        print('-----------')

        # 示例调用
        # 假设这些变量已经定义并初始化
        # iddb_test, iddb_train, fileDB_test, fileDB_train, s, ntest, ntrain, path_rst, avgacc

        # 调用函数

    calculate_rank1_accuracy(iddb_test, iddb_train, fileDB_test, fileDB_train, s, ntest, ntrain, path_rst)
    # with open(path_rst + 'veriEER/rank1.txt', 'w') as f:
    # f.write('rank-1 acc: %.3f%%' % rankacc)


# Train dataset
def Dataset():

    src_dataset_1 = DataLoader(
        MyDataset(txt='./Data//train_MSBLUE .txt', transforms=None, train=True, imside=128,
                  outchannels=1), batch_size=batch_size, num_workers=2, shuffle=True)
    src_dataset_2 = DataLoader(
        MyDataset(txt='./Data//train_MSNIR .txt', transforms=None, train=True, imside=128,
                  outchannels=1), batch_size=batch_size, num_workers=2, shuffle=True)

    src_dataset_3 = DataLoader(
        MyDataset(txt='./Data//train_WHT.txt', transforms=None, train=True,
                  imside=128,
                  outchannels=1), batch_size=batch_size, num_workers=2, shuffle=True)

    src_dataset_4 = DataLoader(
        MyDataset(txt='./Data//train_700.txt', transforms=None, train=True,
                  imside=128,
                  outchannels=1), batch_size=batch_size, num_workers=2, shuffle=True)
    src_dataset_5 = DataLoader(
        MyDataset(txt='./Data//Tongji_print_train.txt', transforms=None, train=True,
                  imside=128,
                  outchannels=1), batch_size=batch_size, num_workers=2, shuffle=True)

    src_dataset_6 = DataLoader(
        MyDataset(txt='./Data//Tongji_vein_train.txt', transforms=None, train=True,
                  imside=128,
                  outchannels=1), batch_size=batch_size, num_workers=2, shuffle=True)
    dataloaders = []
    dataloaders.append(src_dataset_1)
    dataloaders.append(src_dataset_2)
    dataloaders.append(src_dataset_3)
    dataloaders.append(src_dataset_4)
    dataloaders.append(src_dataset_5)
    dataloaders.append(src_dataset_6)
    return dataloaders
def Dataset2():

    from models.dataset import MyDataset2

    #BLUE ↔ NIR
    src_dataset_1 = DataLoader(
        MyDataset2(
            txt='./Data//train_MSBLUE .txt',
            txt_auxiliary='./Data/train_MSNIR .txt',
            transforms=None, train=True, imside=128, outchannels=1
        ), batch_size=batch_size, num_workers=2, shuffle=True)

    src_dataset_2 = DataLoader(
        MyDataset2(
            txt='./Data/train_MSNIR .txt',
            txt_auxiliary='./Data/train_MSBLUE .txt',
            transforms=None, train=True, imside=128, outchannels=1
        ), batch_size=batch_size, num_workers=2, shuffle=True)

    #WHT ↔ 700
    src_dataset_3 = DataLoader(
        MyDataset2(
            txt='./Data/train_WHT.txt',
            txt_auxiliary='./Data/train_700.txt',
            transforms=None, train=True, imside=128, outchannels=1
        ), batch_size=batch_size, num_workers=2, shuffle=True)

    src_dataset_4 = DataLoader(
        MyDataset2(
            txt='./Data/train_700.txt',
            txt_auxiliary='./Data/train_WHT.txt',
            transforms=None, train=True, imside=128, outchannels=1
        ), batch_size=batch_size, num_workers=2, shuffle=True)

    #Tongji_print ↔ Tongji_vein
    src_dataset_5 = DataLoader(
        MyDataset2(
            txt='./Data/Tongji_print_train.txt',
            txt_auxiliary='./Data/Tongji_vein_train.txt',
            transforms=None, train=True, imside=128, outchannels=1
        ), batch_size=batch_size, num_workers=2, shuffle=True)

    src_dataset_6 = DataLoader(
        MyDataset2(
            txt='./Data/Tongji_vein_train.txt',
            txt_auxiliary='./Data/Tongji_print_train.txt',
            transforms=None, train=True, imside=128, outchannels=1
        ), batch_size=batch_size, num_workers=2, shuffle=True)

    dataloaders = []
    dataloaders.append(src_dataset_1)
    dataloaders.append(src_dataset_2)
    dataloaders.append(src_dataset_3)
    dataloaders.append(src_dataset_4)
    dataloaders.append(src_dataset_5)
    dataloaders.append(src_dataset_6)
    return dataloaders

# Train
def fit(run_id, epoch, model, data_loader, optimize=None, phase='training', k=1):

    if phase not in ['training', 'testing']:
        raise TypeError('Invalid phase input!')

    model.train() if phase == 'training' else model.eval()


    running_loss = 0
    entro_loss = 0
    supcon_loss = 0
    arcFace_Loss = 0
    Triplet_loss = 0
    running_correct = 0


    prev_weights = {name: param.clone().detach().requires_grad_(True) for name, param in model.named_parameters()}

    for batch_id, (datas, target) in enumerate(data_loader):
        data = datas[0].cuda()
        data_con = datas[1].cuda()
        target = target.cuda()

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
    global mmdoels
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
            global mmdoels


            for key in server_model.state_dict().keys():



                if 'num_batches_tracked' in key:
                    server_model.state_dict()[key].data.copy_(models[0].state_dict()[key])

                    continue



                is_classification_layer = any(pattern in key for pattern in ['fc1', 'arclayer_', 'drop'])

                if is_classification_layer:



                    print(f"Keeping personalized layer: {key}")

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

                    print(f"Keeping personalized layer: {key}")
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
    return server_model, models, mmdoels
if __name__ == "__main__":


    for run_id in range(8):

        import os
        from datetime import datetime

        base_log_path = "C:/Pycharm/11/PSFed-Palm-main2025-6-3/"
        os.makedirs(base_log_path, exist_ok=True)


        log_file_paths = []
        for i in range(8):
            log_file_path = os.path.join(base_log_path, f"training_log_client_{i}.txt")
            log_file_paths.append(log_file_path)
            with open(log_file_path, 'w') as log_file:
                log_file.write("fedavg\n")
                log_file.write(f"{datetime.now()}\n")

        print(run_id)

        warnings.simplefilter('ignore', category=FutureWarning)

        set_seed(args.seed)
        batch_size = args.batch_size
        epoch_num = args.epoch_num
        num_classes = args.id_num
        weight1 = args.weight1
        weight2 = args.weight2
        weight3 = args.weight3
        weight4 = args.weight4
        mu = args.mu
        communications = args.com

        print('seed:', args.seed)
        print('weight of cross:', weight1)
        print('weight of contra:', weight2)
        print('weight of mse:', weight3)
        print('weight of arcface:', weight4)
        print('mu:', mu)
        print('tempture:', args.temp)

        des_path = args.des_path
        if not os.path.exists(des_path):
            os.makedirs(des_path)

        train_set_files = [
            'C:/Users/PS/Desktop/新建文件夹/train_MSBLUE .txt',
            'C:/Users/PS/Desktop/新建文件夹/train_MSNIR .txt',
            'C:/Users/PS/Desktop/新建文件夹/train_WHT.txt',
            'C:/Users/PS/Desktop/新建文件夹/train_700.txt',
            'C:/Users/PS/Desktop/新建文件夹/Tongji_print_train.txt',
            'C:/Users/PS/Desktop/新建文件夹/Tongji_vein_train.txt',
        ]
        test_set_files = [
            'C:/Users/PS/Desktop/新建文件夹/test_MSBLUE.txt',
            'C:/Users/PS/Desktop/新建文件夹/test_MSNIR.txt',
            'C:/Users/PS/Desktop/新建文件夹/test_WHT.txt',
            'C:/Users/PS/Desktop/新建文件夹/test_700.txt',
            'C:/Users/PS/Desktop/新建文件夹/Tongji_print_test.txt',
            'C:/Users/PS/Desktop/新建文件夹/Tongji_vein_test.txt',
        ]


        names = ['BLUE', 'NIR', 'WHT', '700', 'Tongji_print', 'Tongji_vein']

        client_indices_tensors = torch.tensor([0, 1]).long()
        path_rst = args.path_rst

        if not os.path.exists(path_rst):
            os.makedirs(path_rst)
        print('%s' % (time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())))

        train_datas = Dataset2()

        server_model = co3net(num_classes=num_classes).cuda()
        server_modelcopy = co3net(num_classes=num_classes).cuda()

        best_net = co3net(num_classes=num_classes).cuda()
        current_weights = co3net(num_classes=num_classes).cuda()
        for param in current_weights.parameters():
            if param.requires_grad:
                torch.nn.init.zeros_(param)


        weight_predictor = SimpleWeightPredictor(input_dim=num_classes, hidden_dim=64)
        weight_predictors = [copy.deepcopy(weight_predictor) for idx in range(3)]

        best_nets = [copy.deepcopy(server_model) for idx in range(6)]
        models = [copy.deepcopy(server_model) for idx in range(6)]
        modelshjn = [copy.deepcopy(server_model) for idx in range(6)]
        mmdoels = [copy.deepcopy(server_model) for idx in range(3)]
        mmdoels1 = [copy.deepcopy(server_model) for idx in range(3)]
        mmdoels2 = [copy.deepcopy(server_model) for idx in range(3)]
        optimizers = [torch.optim.Adam(models[idx].parameters(), lr=args.lr) for idx in range(6)]
        schedulers = [lr_scheduler.StepLR(optimizers[idx], step_size=args.redstep, gamma=0.8) for idx in range(6)]

        client_weights = [1 / 3 for i in range(3)]
        criterion = nn.CrossEntropyLoss()
        con_criterion = SupConLoss(temperature=args.temp, base_temperature=args.temp)

        client_indices_tensors = torch.tensor([0, 1]).long()

        bestacc = 0
        bestavgacc = 0
        bestm = 0
        previous_m = 0.0
        besteer = 0



        # pFedLA
        if run_id == 0:  # pFedLA
            import os
            from datetime import datetime
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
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



            base_log_path = "C:/Pycharm/11/PSFed-Palm-main2025-6-3/"
            os.makedirs(base_log_path, exist_ok=True)


            log_file_paths = []
            for i in range(6):
                log_file_path = os.path.join(base_log_path, f"training_log_client_{i}_pFedLA.txt")
                log_file_paths.append(log_file_path)
                with open(log_file_path, 'w') as log_file:
                    log_file.write("pFedLA Dual Modality\n")
                    log_file.write(f"{datetime.now()}\n")

            print('pFedLA Dual Modality')


            embedding_dim = 100
            hidden_dim = 100
            K = 0
            hn_lr = 5e-3


            device = 'cuda' if torch.cuda.is_available() else 'cpu'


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



            for i, (name, param) in enumerate(models[0].named_parameters()):
                if i >= 5:
                    break
                print(f"    {name:40s} | Shape: {str(list(param.shape)):25s}")


            blocks_modality2 = hypernet_modality2.blocks_name


            print("\n" + "=" * 80 + "\n")


            modality1_indices = [0, 2, 4]
            modality2_indices = [1, 3, 5]


            global_to_local = {
                0: 0, 2: 1, 4: 2,
                1: 0, 3: 1, 5: 2
            }



            def print_weight_info(models, modality_name, sample_layers=None):


                if sample_layers is None:
                    all_param_names = [name for name, param in models[0].named_parameters() if param.requires_grad]
                    sample_layers = all_param_names[:1]

                print(f"\n  [{modality_name}] 第1层权重: {sample_layers[0]}")
                for idx, model in enumerate(models):
                    try:
                        param = dict(model.named_parameters())[sample_layers[0]]
                        mean_val = param.data.mean().item()
                        norm_val = param.data.norm().item()
                        print(f"    模型{idx}: mean={mean_val:+.6f}, norm={norm_val:.4f}")
                    except KeyError:
                        print(f"    模型{idx}: 层不存在")



            for com in range(args.com):
                print(f"\n{'=' * 80}")
                print(f"Communication Round {com + 1}/{args.com}")
                print(f"{'=' * 80}")


                modality1_models = [models[0], models[2], models[4]]
                modality2_models = [models[1], models[3], models[5]]
                print_weight_info(modality1_models, "模态1")
                print_weight_info(modality2_models, "模态2")


                modality1_models = [models[0], models[2], models[4]]
                for local_idx, global_idx in enumerate(modality1_indices):
                    print(f"\n  [{names[global_idx]}] Modality1 (local_id={local_idx})", end="")


                    aggregated_params, retain_blocks = pFedLA_communication(
                        hypernet_modality1, modality1_models, local_idx, global_to_local, device
                    )


                    alpha, _ = hypernet_modality1(local_idx)
                    print(f"\n    聚合权重示例(前3块):", end="")
                    for i, (block_name, weights) in enumerate(alpha.items()):
                        if i >= 3:
                            break

                        weights_normalized = weights / weights.sum()
                        weights_cpu = weights_normalized.cpu().detach().numpy()
                        print(f"\n      {block_name}: [{', '.join([f'{w:.3f}' for w in weights_cpu])}]", end="")
                    print()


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


                    if com == 0:
                        with open(log_file_paths[global_idx], 'a') as log_file:
                            log_file.write("pFedLA Modality1\n")
                            log_file.write(f"{datetime.now()}\n")

                    with open(log_file_paths[global_idx], 'a') as log_file:
                        log_file.write(f"{com} {train_loss1} {train_accuracy1} blocks={retain_blocks}\n")


                modality2_models = [models[1], models[3], models[5]]
                for local_idx, global_idx in enumerate(modality2_indices):
                    print(f"\n  [{names[global_idx]}] Modality2 (local_id={local_idx})", end="")


                    aggregated_params, retain_blocks = pFedLA_communication(
                        hypernet_modality2, modality2_models, local_idx, global_to_local, device
                    )


                    alpha, _ = hypernet_modality2(local_idx)
                    print(f"\n    聚合权重示例(前3块):", end="")
                    for i, (block_name, weights) in enumerate(alpha.items()):
                        if i >= 3:
                            break

                        weights_normalized = weights / weights.sum()
                        weights_cpu = weights_normalized.cpu().detach().numpy()
                        print(f"\n      {block_name}: [{', '.join([f'{w:.3f}' for w in weights_cpu])}]", end="")
                    print()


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


                    if com == 0:
                        with open(log_file_paths[global_idx], 'a') as log_file:
                            log_file.write("pFedLA Modality2\n")
                            log_file.write(f"{datetime.now()}\n")

                    with open(log_file_paths[global_idx], 'a') as log_file:
                        log_file.write(f"{com} {train_loss1} {train_accuracy1} blocks={retain_blocks}\n")



            model_save_path = "C:/Pycharm/11/PSFed-Palm-main2025-6-3/saved_models_pFedLA/"
            os.makedirs(model_save_path, exist_ok=True)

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


            weight_predictors[0] = train_weight_network(
                model1=models[0],
                model2=models[1],
                weight_network=weight_predictors[0],
                gallery_file1=train_set_files[0],
                gallery_file2=train_set_files[1],
                batch_size=512
            )

            weight_predictors[1] = train_weight_network(
                model1=models[2],
                model2=models[3],
                weight_network=weight_predictors[1],
                gallery_file1=train_set_files[2],
                gallery_file2=train_set_files[3],
                batch_size=512
            )

            weight_predictors[2] = train_weight_network(
                model1=models[4],
                model2=models[5],
                weight_network=weight_predictors[2],
                gallery_file1=train_set_files[4],
                gallery_file2=train_set_files[5],
                batch_size=512
            )

            # ==================== 测试权重预测器 ====================
            test_with_weight_network(
                model1=models[0],
                model2=models[1],
                weight_network=weight_predictors[0],
                gallery_file1=train_set_files[0],
                gallery_file2=train_set_files[1],
                query_file1=test_set_files[0],
                query_file2=test_set_files[1],
                path_rst='path/to/results',
                roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/pFedLA/00",
                test_name="fedper_weight_network_0"
            )

            test_with_weight_network(
                model1=models[2],
                model2=models[3],
                weight_network=weight_predictors[1],
                gallery_file1=train_set_files[2],
                gallery_file2=train_set_files[3],
                query_file1=test_set_files[2],
                query_file2=test_set_files[3],
                path_rst='path/to/results',
                roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/pFedLA/11",
                test_name="fedper_weight_network_1"
            )

            test_with_weight_network(
                model1=models[4],
                model2=models[5],
                weight_network=weight_predictors[2],
                gallery_file1=train_set_files[4],
                gallery_file2=train_set_files[5],
                query_file1=test_set_files[4],
                query_file2=test_set_files[5],
                path_rst='path/to/results',
                roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/pFedLA/22",
                test_name="fedper_weight_network_2"
            )


            print('------------\n')
            print('单')
            print('Best')

            print(names[0], '->', names[0])
            path_rst = args.path_rst + names[0] + '2' + names[0] + '_best/'
            test0(models[0], train_set_files[0], test_set_files[0], path_rst,
                  roc_save_dir="C:/Users/PS/Desktop/数据 FL-融合/pFedLA/0",
                  test_name="0")

            print(names[1], '->', names[1])
            path_rst = args.path_rst + names[1] + '2' + names[1] + '_best/'
            test0(models[1], train_set_files[1], test_set_files[1], path_rst,
                  roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/pFedLA/1",
                  test_name="1")

            print(names[2], '->', names[2])
            path_rst = args.path_rst + names[2] + '2' + names[2] + '_best/'
            test0(models[2], train_set_files[2], test_set_files[2], path_rst,
                  roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/pFedLA/2",
                  test_name="2")

            print(names[3], '->', names[3])
            path_rst = args.path_rst + names[3] + '2' + names[3] + '_best/'
            test0(models[3], train_set_files[3], test_set_files[3], path_rst,
                  roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/pFedLA/3",
                  test_name="3")

            print(names[4], '->', names[4])
            path_rst = args.path_rst + names[4] + '2' + names[4] + '_best/'
            test0(models[4], train_set_files[4], test_set_files[4], path_rst,
                  roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/pFedLA/4",
                  test_name="4")

            print(names[5], '->', names[5])
            path_rst = args.path_rst + names[5] + '2' + names[5] + '_best/'
            test0(models[5], train_set_files[5], test_set_files[5], path_rst,
                  roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/pFedLA/5",
                  test_name="5")
        # fedfv
        if run_id == 2:
            import os
            from datetime import datetime

            base_log_path = "C:/Pycharm/11/PSFed-Palm-main2025-6-3/"
            os.makedirs(base_log_path, exist_ok=True)


            log_file_paths = []
            for i in range(6):
                log_file_path = os.path.join(base_log_path, f"training_log_client_{i}.txt")
                log_file_paths.append(log_file_path)
                with open(log_file_path, 'w') as log_file:
                    log_file.write("fedavg\n")
                    log_file.write(f"{datetime.now()}\n")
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
                    if com == 0:
                        with open(log_file_paths[idx], 'a') as log_file:
                            log_file.write("fedavg\n")
                            log_file.write(f"{datetime.now()}\n")

                    with open(log_file_paths[idx], 'a') as log_file:
                        log_file.write(f"{com} {train_loss1} {train_accuracy1}\n")

                n = 0
                m = 0.5
                model1s = [models[0], models[2], models[4]]
                model2s = [models[1], models[3], models[5]]
                _, _, _ = communication2(n, m, 'fedfv', server_model, model1s, client_weights)

                _, _, _ = communication2(n, m, 'fedfv', server_model, model2s,
                                         client_weights)
                models = [model1s[0], model2s[0], model1s[1], model2s[1], model1s[2], model2s[2]]


            weight_predictors[0] = train_weight_network(
                model1=models[0],
                model2=models[1],
                weight_network=weight_predictors[0],
                gallery_file1=train_set_files[0],
                gallery_file2=train_set_files[1],
                batch_size=512
            )


            weight_predictors[1] = train_weight_network(
                model1=models[2],
                model2=models[3],
                weight_network=weight_predictors[1],
                gallery_file1=train_set_files[2],
                gallery_file2=train_set_files[3],
                batch_size=512
            )


            weight_predictors[2] = train_weight_network(
                model1=models[4],
                model2=models[5],
                weight_network=weight_predictors[2],
                gallery_file1=train_set_files[4],
                gallery_file2=train_set_files[5],
                batch_size=512
            )

            test_with_weight_network(
                model1=models[0],
                model2=models[1],
                weight_network=weight_predictors[0],
                gallery_file1=train_set_files[0],
                gallery_file2=train_set_files[1],
                query_file1=test_set_files[0],
                query_file2=test_set_files[1],
                path_rst='path/to/results'
            )

            test_with_weight_network(
                model1=models[2],
                model2=models[3],
                weight_network=weight_predictors[1],
                gallery_file1=train_set_files[2],
                gallery_file2=train_set_files[3],
                query_file1=test_set_files[2],
                query_file2=test_set_files[3],
                path_rst='path/to/results'
            )

            test_with_weight_network(
                model1=models[4],
                model2=models[5],
                weight_network=weight_predictors[2],
                gallery_file1=train_set_files[4],
                gallery_file2=train_set_files[5],
                query_file1=test_set_files[4],
                query_file2=test_set_files[5],
                path_rst='path/to/results'
            )

            print('------------\n')
            print('单')
            print('Best')
            avgacc = 0
            avgeer = 0
            print(names[0], '->', names[0])
            path_rst = args.path_rst + names[0] + '2' + names[0] + '_best/'
            test0(models[0], train_set_files[0], test_set_files[0], path_rst)

            print(names[1], '->', names[1])
            path_rst = args.path_rst + names[1] + '2' + names[1] + '_best/'
            test0(models[1], train_set_files[1], test_set_files[1], path_rst)
            print(names[2], '->', names[2])
            path_rst = args.path_rst + names[2] + '2' + names[2] + '_best/'
            test0(models[2], train_set_files[2], test_set_files[2], path_rst)

            print(names[3], '->', names[3])
            path_rst = args.path_rst + names[3] + '2' + names[3] + '_best/'
            test0(models[3], train_set_files[3], test_set_files[3], path_rst)

            print(names[4], '->', names[4])
            path_rst = args.path_rst + names[4] + '2' + names[4] + '_best/'
            test0(models[4], train_set_files[4], test_set_files[4], path_rst)

            print(names[5], '->', names[5])
            path_rst = args.path_rst + names[5] + '2' + names[5] + '_best/'
            test0(models[5], train_set_files[5], test_set_files[5], path_rst)


        # DPFed-Palm
        if run_id == 3:
            def communication3(n, m, mode, server_model, models, client_weights):
                global mmdoels
                with torch.no_grad():


                    if mode.lower() == 'DPFed-Palm':
                        global mmdoels, mmdoels3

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





                return server_model, models, mmdoels
            class ArcFaceLoss(nn.Module):
                def __init__(self, num_classes, feat_dim, s=64.0, m=0.5):
                    super(ArcFaceLoss, self).__init__()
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
                    # 计算分类损失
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
                    index = cos_theta.data * 0.0 - 1.0
                    index.scatter_(1, labels.data.view(-1, 1), 1)
                    index = index.byte()
                    output = cos_theta * 1.0
                    output[index] = cos_theta_m[index]
                    output *= self.s
                    logpt = F.log_softmax(output, dim=1)
                    logpt = logpt.gather(1, labels.view(-1, 1))
                    logpt = logpt.view(-1)
                    pt = logpt.data.exp()

                    # 计算中心损失
                    batch_size = x.size(0)
                    distmat = torch.pow(x, 2).sum(dim=1, keepdim=True).expand(batch_size, self.num_classes) + \
                              torch.pow(self.centers, 2).sum(dim=1, keepdim=True).expand(self.num_classes,
                                                                                         batch_size).t()
                    distmat.addmm_(1, -2, x, self.centers.t())
                    classes = torch.arange(self.num_classes).long()
                    labels = labels.unsqueeze(1).expand(batch_size, self.num_classes)
                    # 将 labels 移动到 GPU 上
                    labels = labels.cuda()
                    # 将 classes 移动到 GPU 上
                    classes = classes.cuda()
                    mask = labels.eq(classes.expand(batch_size, self.num_classes))
                    dist = distmat * mask.float()
                    center_loss = dist.clamp(min=1e-12, max=1e+12).sum() / batch_size

                    # 计算总损失
                    loss = -1 * (1 - pt) * logpt + center_loss

                    return loss
            def fit11(run_id, epoch, model, data_loader, optimize=None, phase='training', k=1):
                # 设置训练或测试模式
                if phase not in ['training', 'testing']:
                    raise TypeError('Invalid phase input!')

                model.train() if phase == 'training' else model.eval()

                # 初始化损失指标
                running_loss = 0
                entro_loss = 0
                supcon_loss = 0
                arcFace_Loss = 0
                Triplet_loss = 0
                running_correct = 0

                # 初始化 MSE 损失函数
                cri_mse = nn.MSELoss().cuda()

                # 获取训练前的模型权重，并设置为 requires_grad=True
                prev_weights = {name: param.clone().detach().requires_grad_(True) for name, param in
                                model.named_parameters()}

                for batch_id, (datas, target) in enumerate(data_loader):
                    data = datas[0].cuda()
                    data_con = datas[1].cuda()
                    target = target.cuda()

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
                    '''        '''
                    # 随机选择锚点样本
                    num_samples = len(fe1)
                    anchor_index = random.randint(0, num_samples - 1)
                    anchor_feature = fe1[anchor_index]
                    anchor_target = target[anchor_index]

                    # 查找正样本和负样本
                    positive_feature = None
                    negative_feature = None

                    while positive_feature is None:
                        for i in range(num_samples):
                            if i != anchor_index and target[i] == anchor_target:
                                positive_feature = fe1[i]
                                break
                        else:
                            anchor_index = random.randint(0, num_samples - 1)
                            anchor_feature = fe1[anchor_index]
                            anchor_target = target[anchor_index]

                    while negative_feature is None:
                        for i in range(num_samples):
                            if i != anchor_index and target[i] != anchor_target:
                                negative_feature = fe1[i]
                                break
                        else:
                            anchor_index = random.randint(0, num_samples - 1)
                            anchor_feature = fe1[anchor_index]
                            anchor_target = target[anchor_index]

                    # 计算损失
                    triplet_loss_fn = nn.TripletMarginLoss(margin=0.5)
                    ce5 = triplet_loss_fn(anchor_feature, positive_feature, negative_feature)

                    ce = criterion(output, target)  # 交叉熵损失
                    ce2 = con_criterion(fe, target)  # 对比损失

                    ce6 = ArcFaceLoss(num_classes=torch.unique(target).size(0), feat_dim=fe1.shape[1], s=64, m=0.5).cuda()
                    loss = weight1 * ce + weight2 * ce2  + ce6.forward(fe1, target) + ce5
                    # loss = ce

                    # loss = weight1 * ce + weight2 * ce2
                    # loss = weight1 * ce + weight2 * ce2  + ce5
                    loss = loss.mean()

                    # 更新运行指标
                    running_loss += loss.data.cpu().numpy()
                    entro_loss += ce.data.cpu().numpy()
                    supcon_loss += ce2.data.cpu().numpy()
                    arcFace_Loss += ce6.forward(fe1, target).data.cpu().numpy().sum()
                    Triplet_loss += ce5.data.cpu().numpy()

                    preds = output.data.max(dim=1, keepdim=True)[1]  # 获取预测值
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

                # 计算平均损失和准确率
                total = len(data_loader.dataset)
                loss = running_loss / total
                entroloss = entro_loss / total
                supconloss = supcon_loss / total
                arcFaceLoss = arcFace_Loss / total
                Tripletloss = Triplet_loss / total
                accuracy = (100.0 * running_correct) / total

                # 输出测试信息
                if epoch % 1 == 0 and phase == 'testing' and k == 1:
                    print(
                        f'Epoch {epoch}: \t{phase} loss is \t{loss:.5f}, Entropy_loss is \t{entroloss:.5f}, SupCon_loss is \t{supconloss:.5f}, arcFace_Loss is \t{arcFaceLoss:.5f}, Triplet_loss is \t{Tripletloss:.5f}; Accuracy is \t{running_correct}/{total} \t{accuracy:.3f}%')

                return loss, accuracy, delta_theta
            def testhjn(model, gallery_file, query_file, path_rst):
                global avgeer, avgacc
                # finished training
                # torch.save(net.state_dict(), 'net_params.pth')
                # torch.save(net, 'net.pkl')

                # print('Finished Trainning')
                # print('the best training acc is: ', bestacc, '%')
                print('Start Testing!')
                print('%s' % (time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())))

                ### Calculate EER

                # path_rst = './Tongji2others/Tongji2IITD/rst_test/'
                # if not os.path.exists(path_rst):
                #     os.makedirs(path_rst)

                path_hard = os.path.join(path_rst, 'rank1_hard')

                # train_set_file = './data/train_IITD.txt'
                # test_set_file = './data/test_IITD.txt'

                trainset = MyDataset(txt=gallery_file, transforms=None, train=True)
                testset = MyDataset(txt=query_file, transforms=None, train=False)

                batch_size = 512  # 128

                data_loader_train = DataLoader(dataset=trainset, batch_size=batch_size, num_workers=2)
                data_loader_test = DataLoader(dataset=testset, batch_size=batch_size, num_workers=2)

                fileDB_train = getFileNames(gallery_file)
                fileDB_test = getFileNames(query_file)

                # output dir
                if not os.path.exists(path_rst):
                    os.makedirs(path_rst)

                if not os.path.exists(path_hard):
                    os.makedirs(path_hard)

                # num_classes = 600  # IITD: 460    KTU: 145    Tongji: 600    REST: 358    XJTU: 200
                net = model

                # device = torch.device("cuda")
                net.cuda()
                net.eval()

                # feature extraction:

                featDB_train = []
                iddb_train = []

                for batch_id, (datas, target) in enumerate(data_loader_train):
                    # break

                    data = datas[0]

                    data = data.cuda()
                    target = target.cuda()

                    codes = net.getFeatureCode(data)
                    codes = codes.cpu().detach().numpy()
                    y = target.cpu().detach().numpy()

                    if batch_id == 0:
                        featDB_train = codes
                        iddb_train = y
                    else:
                        featDB_train = np.concatenate((featDB_train, codes), axis=0)
                        iddb_train = np.concatenate((iddb_train, y))

                print('completed feature extraction for training set.')
                print('featDB_train.shape: ', featDB_train.shape)

                classNumel = len(set(iddb_train))
                num_training_samples = featDB_train.shape[0]
                # assert num_training_samples % classNumel == 0
                trainNum = num_training_samples // classNumel
                print('[classNumel, imgs/class]: ', classNumel, trainNum)
                print('\n')

                featDB_test = []
                iddb_test = []

                print('Start Test Feature Extraction.')
                for batch_id, (datas, target) in enumerate(data_loader_test):

                    data = datas[0]
                    data = data.cuda()
                    target = target.cuda()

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

                        if iddb_test[i] == iddb_train[j]:  # same palm
                            l.append(1)
                        else:
                            l.append(-1)

                # 将有效配对的距离展平为列表（用于EER计算）
                s = dis_matrix[np.isfinite(dis_matrix)].tolist()

                if not os.path.exists(path_rst + 'veriEER'):
                    os.makedirs(path_rst + 'veriEER')
                if not os.path.exists(path_rst + 'veriEER/rank1_hard/'):
                    os.makedirs(path_rst + 'veriEER/rank1_hard/')
                # print(s)
                with open(path_rst + 'veriEER/scores_VeriEER.txt', 'w') as f:
                    for i in range(len(s)):
                        score = str(s[i])
                        label = str(l[i])
                        f.write(score + ' ' + label + '\n')

                sys.stdout.flush()

                def calculate_rank1_accuracy(iddb_test, iddb_train, fileDB_test, fileDB_train, dis_matrix, ntest, ntrain,
                                             path_rst, gallery_file, query_file):
                    global avgacc  # 声明要修改的全局变量
                    corr = 0
                    for i in range(ntest):
                        probeID = iddb_test[i]

                        # 从二维矩阵中取该query的所有距离
                        dis = dis_matrix[i, :]

                        idx = np.argmin(dis)

                        galleryID = iddb_train[idx]

                        if probeID == galleryID:
                            corr += 1
                        '''    
                        else:
                            testname = fileDB_test[i]
                            trainname = fileDB_train[idx]
                            # store similar inter-class samples
                            im_test = cv.imread(testname)
                            im_train = cv.imread(trainname)
                            img = np.concatenate((im_test, im_train), axis=1)
                            cv.imwrite(path_rst + 'veriEER/rank1_hard/%6.4f_%s_%s.png' % (
                                np.min(dis[:]), testname[-13:-4], trainname[-13:-4]), img)
                        '''
                    rankacc = corr / ntest * 100
                    avgacc = avgacc + rankacc
                    print('rank-1 acc: %.3f%%' % rankacc)
                    print('-----------')

                    # 示例调用
                    # 假设这些变量已经定义并初始化
                    # iddb_test, iddb_train, fileDB_test, fileDB_train, s, ntest, ntrain, path_rst, avgacc

                    # 调用函数

                calculate_rank1_accuracy(iddb_test, iddb_train, fileDB_test, fileDB_train, dis_matrix, ntest, ntrain, path_rst, gallery_file, query_file)

                print('平均eer为', avgeer, '平均acc为', avgacc)
            import os
            from datetime import datetime

            avgacc = 0
            avgeer = 0
            bestacc = 0
            bestavgacc = 0
            bestm = 0
            base_log_path = "C:/Pycharm/11/PSFed-Palm-main2025-6-3/"  # 日志基础路径
            os.makedirs(base_log_path, exist_ok=True)

            # 创建4个日志文件
            log_file_paths = []
            for i in range(6):  # 客户端数量
                log_file_path = os.path.join(base_log_path, f"training_log_client_{i}.txt")
                log_file_paths.append(log_file_path)
                with open(log_file_path, 'w') as log_file:
                    log_file.write("fedavg\n")
                    log_file.write(f"{datetime.now()}\n")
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
                    if com == 0:
                        with open(log_file_paths[idx], 'a') as log_file:
                            log_file.write("fedavg\n")
                            log_file.write(f"{datetime.now()}\n")

                    with open(log_file_paths[idx], 'a') as log_file:
                        log_file.write(f"{com} {train_loss1} {train_accuracy1}\n")


                if com < 97:
                    n = 0
                    m = 0
                    model1s = [models[0], models[2], models[4]]
                    model2s = [models[1], models[3], models[5]]
                    _, _, _ = communication3(n, m, 'DPFed-Palm', server_model, model1s, client_weights)

                    _, _, _ = communication3(n, m, 'DPFed-Palm', server_model, model2s,
                                             client_weights)
                    models = [model1s[0], model2s[0], model1s[1], model2s[1], model1s[2], model2s[2]]
                else:
                    n = 0

                    bestm_this_round = 0
                    bestacc_this_round = 0
                    m_search_results = {}

                    for m in np.arange(0, 1.1, 0.1):
                        print('当前m', m)

                        mmdoels1 = [models[0], models[2], models[4]]
                        mmdoels2 = [models[1], models[3], models[5]]
                        _, _, _ = communication3(n, m, 'DPFed-Palm', server_model, mmdoels1, client_weights)

                        _, _, _ = communication3(n, m, 'DPFed-Palm', server_model, mmdoels2,
                                                 client_weights)

                        modelshjn = [mmdoels1[0], mmdoels2[0], mmdoels1[1], mmdoels2[1], mmdoels1[2], mmdoels2[2]]

                        avgacc = 0
                        avgeer = 0


                        for model_id in [0, 2, 4]:
                            for target_id in [0, 2, 4]:
                                print(names[model_id], '->', names[target_id])
                                path_rst = args.path_rst + names[model_id] + '2' + names[target_id] + '_best/'
                                testhjn(modelshjn[model_id], train_set_files[target_id], train_set_files[target_id],
                                        path_rst)


                        for model_id in [1, 3, 5]:
                            for target_id in [1, 3, 5]:
                                print(names[model_id], '->', names[target_id])
                                path_rst = args.path_rst + names[model_id] + '2' + names[target_id] + '_best/'
                                testhjn(modelshjn[model_id], train_set_files[target_id], train_set_files[target_id],
                                        path_rst)


                        current_acc = avgacc / 18
                        m_search_results[m] = current_acc


                        if current_acc > bestacc_this_round:
                            bestacc_this_round = current_acc
                            bestm_this_round = m


                    print('\n' + '=' * 60)
                    print(f'第 {com + 1} 轮 (后3轮) m值搜索结果汇总:')
                    print('=' * 60)
                    print(f'{"m值":<10}{"平均Acc":<15}{"状态":<10}')
                    print('-' * 35)
                    for m_val in sorted(m_search_results.keys()):
                        acc = m_search_results[m_val]
                        marker = '  ← 最优' if m_val == bestm_this_round else ''
                        print(f'{m_val:<10.1f}{acc:<15.4f}{marker}')
                    print('=' * 60)
                    print(f'本轮最佳m = {bestm_this_round}, 准确率 = {bestacc_this_round:.4f}%')
                    print('=' * 60 + '\n')

                    print('本轮最佳m', bestm_this_round, '准确率', bestacc_this_round)


                    model1s = [models[0], models[2], models[4]]
                    model2s = [models[1], models[3], models[5]]
                    n = 0
                    m = bestm_this_round
                    _, _, _ = communication3(n, m, 'DPFed-Palm', server_model, model1s, client_weights)

                    _, _, _ = communication3(n, m, 'DPFed-Palm', server_model, model2s,
                                             client_weights)
                    models = [model1s[0], model2s[0], model1s[1], model2s[1], model1s[2], model2s[2]]


            weight_predictors[0] = train_weight_network(
                model1=models[0],
                model2=models[1],
                weight_network=weight_predictors[0],
                gallery_file1=train_set_files[0],
                gallery_file2=train_set_files[1],
                batch_size=512
            )


            weight_predictors[1] = train_weight_network(
                model1=models[2],
                model2=models[3],
                weight_network=weight_predictors[1],
                gallery_file1=train_set_files[2],
                gallery_file2=train_set_files[3],
                batch_size=512
            )


            weight_predictors[2] = train_weight_network(
                model1=models[4],
                model2=models[5],
                weight_network=weight_predictors[2],
                gallery_file1=train_set_files[4],
                gallery_file2=train_set_files[5],
                batch_size=512
            )

            test_with_weight_network(
                model1=models[0],
                model2=models[1],
                weight_network=weight_predictors[0],
                gallery_file1=train_set_files[0],
                gallery_file2=train_set_files[1],
                query_file1=test_set_files[0],
                query_file2=test_set_files[1],
                path_rst='path/to/results'
            )

            test_with_weight_network(
                model1=models[2],
                model2=models[3],
                weight_network=weight_predictors[1],
                gallery_file1=train_set_files[2],
                gallery_file2=train_set_files[3],
                query_file1=test_set_files[2],
                query_file2=test_set_files[3],
                path_rst='path/to/results'
            )

            test_with_weight_network(
                model1=models[4],
                model2=models[5],
                weight_network=weight_predictors[2],
                gallery_file1=train_set_files[4],
                gallery_file2=train_set_files[5],
                query_file1=test_set_files[4],
                query_file2=test_set_files[5],
                path_rst='path/to/results'
            )

            print('------------\n')
            print('单')
            print('Best')
            avgacc = 0
            avgeer = 0
            print(names[0], '->', names[0])
            path_rst = args.path_rst + names[0] + '2' + names[0] + '_best/'
            test0(models[0], train_set_files[0], test_set_files[0], path_rst)

            print(names[1], '->', names[1])
            path_rst = args.path_rst + names[1] + '2' + names[1] + '_best/'
            test0(models[1], train_set_files[1], test_set_files[1], path_rst)
            print(names[2], '->', names[2])
            path_rst = args.path_rst + names[2] + '2' + names[2] + '_best/'
            test0(models[2], train_set_files[2], test_set_files[2], path_rst)

            print(names[3], '->', names[3])
            path_rst = args.path_rst + names[3] + '2' + names[3] + '_best/'
            test0(models[3], train_set_files[3], test_set_files[3], path_rst)

            print(names[4], '->', names[4])
            path_rst = args.path_rst + names[4] + '2' + names[4] + '_best/'
            test0(models[4], train_set_files[4], test_set_files[4], path_rst)

            print(names[5], '->', names[5])
            path_rst = args.path_rst + names[5] + '2' + names[5] + '_best/'
            test0(models[5], train_set_files[5], test_set_files[5], path_rst)


        # w/o FL
        if run_id == 4:

            import os
            from datetime import datetime

            base_log_path = "C:/Pycharm/11/PSFed-Palm-main2025-6-3/"
            os.makedirs(base_log_path, exist_ok=True)


            log_file_paths = []
            for i in range(6):
                log_file_path = os.path.join(base_log_path, f"training_log_client_{i}.txt")
                log_file_paths.append(log_file_path)
                with open(log_file_path, 'w') as log_file:
                    log_file.write("fedavg\n")
                    log_file.write(f"{datetime.now()}\n")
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
                    if com == 0:
                        with open(log_file_paths[idx], 'a') as log_file:
                            log_file.write("fedavg\n")
                            log_file.write(f"{datetime.now()}\n")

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

            weight_predictors[0] = train_weight_network(
                model1=models[0],
                model2=models[1],
                weight_network=weight_predictors[0],
                gallery_file1=train_set_files[0],
                gallery_file2=train_set_files[1],
                batch_size=512
            )


            weight_predictors[1] = train_weight_network(
                model1=models[2],
                model2=models[3],
                weight_network=weight_predictors[1],
                gallery_file1=train_set_files[2],
                gallery_file2=train_set_files[3],
                batch_size=512
            )


            weight_predictors[2] = train_weight_network(
                model1=models[4],
                model2=models[5],
                weight_network=weight_predictors[2],
                gallery_file1=train_set_files[4],
                gallery_file2=train_set_files[5],
                batch_size=512
            )

            test_with_weight_network(
                model1=models[0],
                model2=models[1],
                weight_network=weight_predictors[0],
                gallery_file1=train_set_files[0],
                gallery_file2=train_set_files[1],
                query_file1=test_set_files[0],
                query_file2=test_set_files[1],
                path_rst='path/to/results',
                roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/wu fl/00",
                test_name="fedper_weight_network_0"

            )

            test_with_weight_network(
                model1=models[2],
                model2=models[3],
                weight_network=weight_predictors[1],
                gallery_file1=train_set_files[2],
                gallery_file2=train_set_files[3],
                query_file1=test_set_files[2],
                query_file2=test_set_files[3],
                path_rst='path/to/results',
                roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/wu fl/11",
                test_name="fedper_weight_network_0"

            )

            test_with_weight_network(
                model1=models[4],
                model2=models[5],
                weight_network=weight_predictors[2],
                gallery_file1=train_set_files[4],
                gallery_file2=train_set_files[5],
                query_file1=test_set_files[4],
                query_file2=test_set_files[5],
                path_rst='path/to/results',
                roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/wu fl/22",
                test_name="fedper_weight_network_0"

            )

            print('------------\n')
            print('单')
            print('Best')
            avgacc = 0
            avgeer = 0
            print(names[0], '->', names[0])
            path_rst = args.path_rst + names[0] + '2' + names[0] + '_best/'
            test0(models[0], train_set_files[0], test_set_files[0], path_rst,
                  roc_save_dir="C:/Users/PS/Desktop/数据 FL-融合/wu fl/0",
                  test_name="0"
                  )

            print(names[1], '->', names[1])
            path_rst = args.path_rst + names[1] + '2' + names[1] + '_best/'
            test0(models[1], train_set_files[1], test_set_files[1], path_rst,
                  roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/wu fl/1",
                  test_name="1"
                  )
            print(names[2], '->', names[2])
            path_rst = args.path_rst + names[2] + '2' + names[2] + '_best/'
            test0(models[2], train_set_files[2], test_set_files[2], path_rst,
                  roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/wu fl/2",
                  test_name="2"
                  )

            print(names[3], '->', names[3])
            path_rst = args.path_rst + names[3] + '2' + names[3] + '_best/'
            test0(models[3], train_set_files[3], test_set_files[3], path_rst,
                  roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/wu fl/3",
                  test_name="3"
                  )

            print(names[4], '->', names[4])
            path_rst = args.path_rst + names[4] + '2' + names[4] + '_best/'
            test0(models[4], train_set_files[4], test_set_files[4], path_rst,
                  roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/wu fl/4",
                  test_name="4"
                  )

            print(names[5], '->', names[5])
            path_rst = args.path_rst + names[5] + '2' + names[5] + '_best/'
            test0(models[5], train_set_files[5], test_set_files[5], path_rst,
                  roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/wu fl/5",
                  test_name="5"
                  )
        # fedavg
        if run_id == 5:
            import os
            from datetime import datetime

            print('120 fedavg')
            base_log_path = "C:/Pycharm/11/PSFed-Palm-main2025-6-3/"
            os.makedirs(base_log_path, exist_ok=True)


            log_file_paths = []
            for i in range(6):
                log_file_path = os.path.join(base_log_path, f"training_log_client_{i}.txt")
                log_file_paths.append(log_file_path)
                with open(log_file_path, 'w') as log_file:
                    log_file.write("fedavg\n")
                    log_file.write(f"{datetime.now()}\n")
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
                    if com == 0:
                        with open(log_file_paths[idx], 'a') as log_file:
                            log_file.write("fedavg\n")
                            log_file.write(f"{datetime.now()}\n")

                    with open(log_file_paths[idx], 'a') as log_file:
                        log_file.write(f"{com} {train_loss1} {train_accuracy1}\n")

                n = 0
                m = 0
                model1s = [models[0], models[2], models[4]]
                model2s = [models[1], models[3], models[5]]
                _, _, _ = communication2(n, m, 'fedavg', server_model, model1s, client_weights)

                _, _, _ = communication2(n, m, 'fedavg', server_model, model2s,
                                         client_weights)
                models = [model1s[0], model2s[0], model1s[1], model2s[1], model1s[2], model2s[2]]


            model_save_path = "C:/Pycharm/11/PSFed-Palm-main2025-6-3/saved_models/fedavg"
            os.makedirs(model_save_path, exist_ok=True)

            for i in range(6):
                model_filename = f"{names[i]}_federated_model.pth"
                model_save_file = os.path.join(model_save_path, model_filename)
                torch.save(models[i].state_dict(), model_save_file)
                print(f"已保存模型 {names[i]} 权重到: {model_save_file}")

            print("所有模型权重保存完成！\n")


            weight_predictors[0] = train_weight_network(
                model1=models[0],
                model2=models[1],
                weight_network=weight_predictors[0],
                gallery_file1=train_set_files[0],
                gallery_file2=train_set_files[1],
                batch_size=512
            )


            weight_predictors[1] = train_weight_network(
                model1=models[2],
                model2=models[3],
                weight_network=weight_predictors[1],
                gallery_file1=train_set_files[2],
                gallery_file2=train_set_files[3],
                batch_size=512
            )


            weight_predictors[2] = train_weight_network(
                model1=models[4],
                model2=models[5],
                weight_network=weight_predictors[2],
                gallery_file1=train_set_files[4],
                gallery_file2=train_set_files[5],
                batch_size=512
            )

            test_with_weight_network(
                model1=models[0],
                model2=models[1],
                weight_network=weight_predictors[0],
                gallery_file1=train_set_files[0],
                gallery_file2=train_set_files[1],
                query_file1=test_set_files[0],
                query_file2=test_set_files[1],
                path_rst='path/to/results'
            )

            test_with_weight_network(
                model1=models[2],
                model2=models[3],
                weight_network=weight_predictors[1],
                gallery_file1=train_set_files[2],
                gallery_file2=train_set_files[3],
                query_file1=test_set_files[2],
                query_file2=test_set_files[3],
                path_rst='path/to/results'
            )

            test_with_weight_network(
                model1=models[4],
                model2=models[5],
                weight_network=weight_predictors[2],
                gallery_file1=train_set_files[4],
                gallery_file2=train_set_files[5],
                query_file1=test_set_files[4],
                query_file2=test_set_files[5],
                path_rst='path/to/results'
            )

            print('------------\n')
            print('单')
            print('Best')
            avgacc = 0
            avgeer = 0
            print(names[0], '->', names[0])
            path_rst = args.path_rst + names[0] + '2' + names[0] + '_best/'
            test0(models[0], train_set_files[0], test_set_files[0], path_rst)

            print(names[1], '->', names[1])
            path_rst = args.path_rst + names[1] + '2' + names[1] + '_best/'
            test0(models[1], train_set_files[1], test_set_files[1], path_rst)
            print(names[2], '->', names[2])
            path_rst = args.path_rst + names[2] + '2' + names[2] + '_best/'
            test0(models[2], train_set_files[2], test_set_files[2], path_rst)

            print(names[3], '->', names[3])
            path_rst = args.path_rst + names[3] + '2' + names[3] + '_best/'
            test0(models[3], train_set_files[3], test_set_files[3], path_rst)

            print(names[4], '->', names[4])
            path_rst = args.path_rst + names[4] + '2' + names[4] + '_best/'
            test0(models[4], train_set_files[4], test_set_files[4], path_rst)

            print(names[5], '->', names[5])
            path_rst = args.path_rst + names[5] + '2' + names[5] + '_best/'
            test0(models[5], train_set_files[5], test_set_files[5], path_rst)


        # fedprox
        if run_id == 6:
            import os
            from datetime import datetime

            base_log_path = "C:/Pycharm/11/PSFed-Palm-main2025-6-3/"
            os.makedirs(base_log_path, exist_ok=True)


            log_file_paths = []
            for i in range(6):
                log_file_path = os.path.join(base_log_path, f"training_log_client_{i}.txt")
                log_file_paths.append(log_file_path)
                with open(log_file_path, 'w') as log_file:
                    log_file.write("fedavg\n")
                    log_file.write(f"{datetime.now()}\n")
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
                    if com == 0:
                        with open(log_file_paths[idx], 'a') as log_file:
                            log_file.write("fedavg\n")
                            log_file.write(f"{datetime.now()}\n")

                    with open(log_file_paths[idx], 'a') as log_file:
                        log_file.write(f"{com} {train_loss1} {train_accuracy1}\n")

                n = 0
                m = 0
                model1s = [models[0], models[2], models[4]]
                model2s = [models[1], models[3], models[5]]
                _, _, _ = communication2(n, m, 'fedprox', server_model, model1s, client_weights)

                _, _, _ = communication2(n, m, 'fedprox', server_model, model2s,
                                         client_weights)
                models = [model1s[0], model2s[0], model1s[1], model2s[1], model1s[2], model2s[2]]


            for model in models:
                model.eval()
                for param in model.parameters():
                    param.requires_grad = False

            weight_predictors[0] = train_weight_network(
                model1=models[0],
                model2=models[1],
                weight_network=weight_predictors[0],
                gallery_file1=train_set_files[0],
                gallery_file2=train_set_files[1],
                batch_size=512
            )


            weight_predictors[1] = train_weight_network(
                model1=models[2],
                model2=models[3],
                weight_network=weight_predictors[1],
                gallery_file1=train_set_files[2],
                gallery_file2=train_set_files[3],
                batch_size=512
            )


            weight_predictors[2] = train_weight_network(
                model1=models[4],
                model2=models[5],
                weight_network=weight_predictors[2],
                gallery_file1=train_set_files[4],
                gallery_file2=train_set_files[5],
                batch_size=512
            )

            test_with_weight_network(
                model1=models[0],
                model2=models[1],
                weight_network=weight_predictors[0],
                gallery_file1=train_set_files[0],
                gallery_file2=train_set_files[1],
                query_file1=test_set_files[0],
                query_file2=test_set_files[1],
                path_rst='path/to/results',
                roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/fedprox/00",
                test_name="fedper_weight_network_0"

            )

            test_with_weight_network(
                model1=models[2],
                model2=models[3],
                weight_network=weight_predictors[1],
                gallery_file1=train_set_files[2],
                gallery_file2=train_set_files[3],
                query_file1=test_set_files[2],
                query_file2=test_set_files[3],
                path_rst='path/to/results',
                roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/fedprox/11",
                test_name="fedper_weight_network_0"

            )

            test_with_weight_network(
                model1=models[4],
                model2=models[5],
                weight_network=weight_predictors[2],
                gallery_file1=train_set_files[4],
                gallery_file2=train_set_files[5],
                query_file1=test_set_files[4],
                query_file2=test_set_files[5],
                path_rst='path/to/results',
                roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/fedprox/22",
                test_name="fedper_weight_network_0"

            )

            print('------------\n')
            print('单')
            print('Best')
            avgacc = 0
            avgeer = 0
            print(names[0], '->', names[0])
            path_rst = args.path_rst + names[0] + '2' + names[0] + '_best/'
            test0(models[0], train_set_files[0], test_set_files[0], path_rst,
                  roc_save_dir="C:/Users/PS/Desktop/数据 FL-融合/fedprox/0",
                  test_name="0"
                  )

            print(names[1], '->', names[1])
            path_rst = args.path_rst + names[1] + '2' + names[1] + '_best/'
            test0(models[1], train_set_files[1], test_set_files[1], path_rst,
                  roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/fedprox/1",
                  test_name="1"
                  )
            print(names[2], '->', names[2])
            path_rst = args.path_rst + names[2] + '2' + names[2] + '_best/'
            test0(models[2], train_set_files[2], test_set_files[2], path_rst,
                  roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/fedprox/2",
                  test_name="2"
                  )

            print(names[3], '->', names[3])
            path_rst = args.path_rst + names[3] + '2' + names[3] + '_best/'
            test0(models[3], train_set_files[3], test_set_files[3], path_rst,
                  roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/fedprox/3",
                  test_name="3"
                  )

            print(names[4], '->', names[4])
            path_rst = args.path_rst + names[4] + '2' + names[4] + '_best/'
            test0(models[4], train_set_files[4], test_set_files[4], path_rst,
                  roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/fedprox/4",
                  test_name="4"
                  )

            print(names[5], '->', names[5])
            path_rst = args.path_rst + names[5] + '2' + names[5] + '_best/'
            test0(models[5], train_set_files[5], test_set_files[5], path_rst,
                  roc_save_dir=f"C:/Users/PS/Desktop/数据 FL-融合/fedprox/5",
                  test_name="5"
                  )
        # fedper
        if run_id == 7:
            import os
            from datetime import datetime

            base_log_path = "C:/Pycharm/11/PSFed-Palm-main2025-6-3/"
            os.makedirs(base_log_path, exist_ok=True)


            log_file_paths = []
            for i in range(6):
                log_file_path = os.path.join(base_log_path, f"training_log_client_{i}.txt")
                log_file_paths.append(log_file_path)
                with open(log_file_path, 'w') as log_file:
                    log_file.write("fedavg\n")
                    log_file.write(f"{datetime.now()}\n")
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
                    if com == 0:
                        with open(log_file_paths[idx], 'a') as log_file:
                            log_file.write("fedavg\n")
                            log_file.write(f"{datetime.now()}\n")

                    with open(log_file_paths[idx], 'a') as log_file:
                        log_file.write(f"{com} {train_loss1} {train_accuracy1}\n")

                n = 0
                m = 0
                model1s = [models[0], models[2], models[4]]
                model2s = [models[1], models[3], models[5]]
                _, _, _ = communication2(n, m, 'fedper', server_model, model1s, client_weights)

                _, _, _ = communication2(n, m, 'fedper', server_model, model2s,
                                         client_weights)
                models = [model1s[0], model2s[0], model1s[1], model2s[1], model1s[2], model2s[2]]


            weight_predictors[0] = train_weight_network(
                model1=models[0],
                model2=models[1],
                weight_network=weight_predictors[0],
                gallery_file1=train_set_files[0],
                gallery_file2=train_set_files[1],
                batch_size=512
            )


            weight_predictors[1] = train_weight_network(
                model1=models[2],
                model2=models[3],
                weight_network=weight_predictors[1],
                gallery_file1=train_set_files[2],
                gallery_file2=train_set_files[3],
                batch_size=512
            )


            weight_predictors[2] = train_weight_network(
                model1=models[4],
                model2=models[5],
                weight_network=weight_predictors[2],
                gallery_file1=train_set_files[4],
                gallery_file2=train_set_files[5],
                batch_size=512
            )

            test_with_weight_network(
                model1=models[0],
                model2=models[1],
                weight_network=weight_predictors[0],
                gallery_file1=train_set_files[0],
                gallery_file2=train_set_files[1],
                query_file1=test_set_files[0],
                query_file2=test_set_files[1],
                path_rst='path/to/results'
            )

            test_with_weight_network(
                model1=models[2],
                model2=models[3],
                weight_network=weight_predictors[1],
                gallery_file1=train_set_files[2],
                gallery_file2=train_set_files[3],
                query_file1=test_set_files[2],
                query_file2=test_set_files[3],
                path_rst='path/to/results'
            )

            test_with_weight_network(
                model1=models[4],
                model2=models[5],
                weight_network=weight_predictors[2],
                gallery_file1=train_set_files[4],
                gallery_file2=train_set_files[5],
                query_file1=test_set_files[4],
                query_file2=test_set_files[5],
                path_rst='path/to/results'
            )

            print('------------\n')
            print('单')
            print('Best')
            avgacc = 0
            avgeer = 0
            print(names[0], '->', names[0])
            path_rst = args.path_rst + names[0] + '2' + names[0] + '_best/'
            test0(models[0], train_set_files[0], test_set_files[0], path_rst)

            print(names[1], '->', names[1])
            path_rst = args.path_rst + names[1] + '2' + names[1] + '_best/'
            test0(models[1], train_set_files[1], test_set_files[1], path_rst)
            print(names[2], '->', names[2])
            path_rst = args.path_rst + names[2] + '2' + names[2] + '_best/'
            test0(models[2], train_set_files[2], test_set_files[2], path_rst)

            print(names[3], '->', names[3])
            path_rst = args.path_rst + names[3] + '2' + names[3] + '_best/'
            test0(models[3], train_set_files[3], test_set_files[3], path_rst)

            print(names[4], '->', names[4])
            path_rst = args.path_rst + names[4] + '2' + names[4] + '_best/'
            test0(models[4], train_set_files[4], test_set_files[4], path_rst)

            print(names[5], '->', names[5])
            path_rst = args.path_rst + names[5] + '2' + names[5] + '_best/'
            test0(models[5], train_set_files[5], test_set_files[5], path_rst)




