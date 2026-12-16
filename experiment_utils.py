"""Datasets, seeding, and single-modality evaluation for both experiments."""

import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from MetaFuse import report_verification_scores, save_roc_data_and_plot
from models import MyDataset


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


def Dataset2(train_set_files, batch_size):
    from models.dataset import MyDataset2

    loaders = []
    for start in range(0, len(train_set_files), 2):
        first, second = train_set_files[start:start + 2]
        for source, auxiliary in ((first, second), (second, first)):
            dataset = MyDataset2(txt=source, txt_auxiliary=auxiliary, transforms=None,
                                 train=True, imside=128, outchannels=1)
            loaders.append(DataLoader(dataset, batch_size=batch_size, num_workers=2, shuffle=True))
    return loaders


def test0(model, gallery_file, query_file,  roc_save_dir=None, test_name="test0"):
    print('Start Testing!')

    trainset = MyDataset(txt=gallery_file, transforms=None, train=False)
    testset = MyDataset(txt=query_file, transforms=None, train=False)

    batch_size = 512

    data_loader_train = DataLoader(dataset=trainset, batch_size=batch_size, num_workers=2)
    data_loader_test = DataLoader(dataset=testset, batch_size=batch_size, num_workers=2)


    net = model

    net.cuda()
    net.eval()

    featDB_train = []
    iddb_train = []

    for batch_id, (datas, target) in enumerate(data_loader_train):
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

    featDB_test = []
    iddb_test = []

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

    best_gallery = np.asarray(s).reshape(ntest, ntrain).argmin(axis=1)
    rank1 = 100.0 * np.mean(iddb_test == iddb_train[best_gallery])
    print('Rank-1 accuracy: %.3f%%' % rank1)

    if roc_save_dir is not None:
        report_verification_scores(s, l, roc_save_dir)
        save_roc_data_and_plot(s, l, roc_save_dir, test_name)
