# Fed-XCal: Federated cross-modal calibration for privacy-preserving hand biometric recognition

This is the official PyTorch implementation of **Fed-XCal**.

#### Abstract
Decentralized intelligence is essential for privacy-sensitive identity authentication, yet it faces an inherent conflict between model performance and data privacy. Data heterogeneity across distributed clients leads to significant feature space drift, which undermines the reliability of the aggregated global model. While existing methods attempt to mitigate such drift by relying on global consensus to guide local training and federated aggregation, they remain inherently passive rather than actively restoring performance. To address this challenge, we propose Fed-XCal, a Federated Cross-modal Calibration framework that actively calibrates both feature and decision spaces by using the natural consistency between different hand biometric modalities as a reliable anchor. It enables autonomous self-correction of drifted representations at the local level, while dynamically weighing predictive reliability for a metacognitive fusion of cross-modal information. Extensive evaluations on hand-based multi-modal datasets demonstrate the robustness of Fed-XCal under extreme non-IID settings. Specifically, for heterogeneous palmprint and palm vein datasets, the proposed Fed-XCal establishes substantial margins over state-of-the-art methods across both identification and verification scenarios. Furthermore, our method exhibits strong generalization when extended to other hand-based biometric modalities and training paradigms. Crucially, this cross-modal success establishes that intrinsic multi-modal consistency can effectively overcome single-view heterogeneity for next-generation distributed hand biometrics.


#### Requirements
Our codes were implemented by PyTorch and CUDA. If you wanna try our method, please first install the necessary packages as follows:
```bash
pip install -r requirements.txt
```

#### Data Preprocessing
Both the training and testing sets are loaded as .txt files. Each line in the text file represents the content of an image in the dataset. The specific format is:
Image_Path Image_Label (i.e., two columns per line, separated by a space).

You can directly run the following script to generate these text files (code refers to ./genText.py by https://github.com/Zi-YuanYang/CCNet):
```bash
python ./genText.py
```

#### Training

Choose the entry point for your modalities.

- **Palmprint–palm vein**  `main.py` (BLUE–NIR, WHT–700, and TP–TV). The default is 100 communication rounds and 1,300 classes. This entry enables pairwise FedAvg after the two same-modality aggregations.
- **Fingerprint–finger vein**  `main_finger.py` (FV-USM–ST, HKPU–SR, and SV–SP). The default is 30 communication rounds and 1,389 classes. This entry uses CMRA during local training and aggregates the two modality groups separately.

Generate the fingerprint and finger-vein split and start training from the repository root.

```bash
python genText.py --finger
python main_finger.py
```

The generator takes the first three images per identity for training and the remaining images for testing, following the order in the paired raw lists. Ensure that the image paths in the lists resolve on your machine. To reuse an existing split, run `python main_finger.py --data-dir PATH` with paired `client_0_train.txt` through `client_5_train.txt` and the corresponding `_test.txt` files. The client order is FV-USM, ST, HKPU, SR, SV, SP. Finger results and MetaFuse checkpoints are saved under `Results/finger/`.

Each client learns its own uncertainty-based loss weights during local training and carries them across communication rounds. Palm clients learn five weights. Finger clients learn six, including CMRA.

MetaFuse trains on clean pairs by default. Add `--metafuse-damage` to either entry point to train each fusion network with three versions of every training pair. These are the clean pair, the pair with noise in the first modality, and the pair with noise in the second modality. Gaussian noise with a standard deviation of 0.20 on the [0, 1] pixel scale is applied before preprocessing. The evaluation inputs stay clean. Results are written to `Results/metafuse_damage/` for palm and `Results/finger/metafuse_damage/` for finger.

After you prepare the training and testing texts, you can configure the framework via command-line arguments. 

* `--batch_size`: The size of batch to be used for local training. (default: `512`)
* `--epoch_num`: The number of local training epochs. (default: `3`)
* `--com`: The number of federated communication rounds. (defaults: `100` for palm, `30` for finger)
* `--temp`: The temperature value in the contrastive loss. (default: `0.07`)
* `--weight1`: The weight of cross-entropy loss when uncertainty weighting is not used. (default: `0.7`)
* `--weight2`: The weight of contrastive loss when uncertainty weighting is not used. (default: `0.15`)
* `--weight3`: The weight of Prox loss when uncertainty weighting is not used. (default: `1.0`)
* `--weight4`: The weight of Arcface loss when uncertainty weighting is not used. (default: `0.01`)
* `--weight5`: The weight of Center loss when uncertainty weighting is not used. (default: `0.1`)
* `--mu`: The intensity in the Prox loss. (default: `1e-2`)
* `--arcface_s`: The scale factor for Arcface loss. (default: `64.0`)
* `--arcface_m`: The angular margin for Arcface loss. (default: `0.5`)
* `--center_alpha`: The update rate for the center points for Center loss. (default: `0.5`)
* `--feat_dim`: The dimension of features. (default: `6144`)
* `--lr`: The initial training learning rate. (default: `0.001`)
* `--hidden_dim`: The hidden layer dimension of the weight prediction network. (default: `64`)
* `--wn_lr`: Learning rate for the weight network. (default: `0.01`)
* `--wn_weight_decay`: Weight decay for the weight network. (default: `1e-4`)
* `--wn_step_size`: Step size for weight network LR scheduler. (default: `50`)
* `--wn_gamma`: Gamma decay for weight network LR scheduler. (default: `0.8`)
* `--wn_epochs`: Number of epochs to train the weight network. (default: `500`)
* `--id_num`: The total number of identity classes across all clients. (defaults: `1300` for palm, `1389` for finger)
* `--gpu_id`: The ID of the training GPU. (default: `'1'`)
* `--seed`: The random seed. (default: `42`)
* `--model_save_dir`: The directory for saving the six backbone checkpoints.

#### Acknowledgments
Thanks to all my cooperators, they contributed so much to this work.

#### Reference
We refer to the following repositories:
* https://github.com/Zi-YuanYang/PSFed-Palm
* https://github.com/Zi-YuanYang/CCNet
