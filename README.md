# Supplementary Material for "Reliable Face Ethnicity and Gender Inference"

[![arXiv](https://img.shields.io/badge/arXiv-2612.32401-b31b1b.svg)](https://arxiv.org/pdf/2612.32401)

This repository contains the source code for the experiments presented in our paper [**Reliable Face Ethnicity and Gender Inference**](https://arxiv.org/pdf/2612.32401).

Our work proposes a modular, reproducible, and reliable pipeline and dataset for Demographic Attribute Inference (DAI) by leveraging pretrained face recognition (FR) models combined with non-linear SVM classifiers. This approach is evaluated across three key dimensions: **accuracy**, **fairness**, and a novel **robustness** metric we introduce called Homogeneity Entropy (HomE), which measures intra-identity prediction consistency.

## ⚠️ Use of the released weights and code
The code and model weights provided in this repository must be used exclusively for model bias quantification or mitigation.

Users are strictly prohibited from utilizing the released materials for any other applications. By accessing these resources, you agree to limit their usage solely to the evaluation of model fairness and the development of strategies to mitigate algorithmic bias.

## 📝 Table of Contents
* [Installation](#installation)
* [Dataset Setup](#dataset-setup)
* [Running the Evaluation](#running-the-evaluation)
* [Datasets and Weights](#NextRelease)

---

## ⚙️ Installation

The code is written in Python and relies on several common scientific computing libraries.

**1. Prerequisites:**
* Python 3.9+
* An NVIDIA GPU with CUDA is strongly recommended for reasonable performance, as kernel matrix computations are GPU-accelerated using PyTorch.

**2. Set Up a Virtual Environment (Recommended):**

Install uv and run the following command 
```bash
uv sync
```
This will create a .venv folder (virtual environment) at the root of the project. Activate it with the command :
```bash
source .venv/bin/activate
```
### Dataset Setup Section

## 🗂️ Dataset Setup

Our experiments utilize several public datasets for training the SVM classifier and for evaluation:
* **WebFACE**
* **FairFace**
* **BUPT-BalancedFace (BUPT)**
* **Racial Faces in-the-Wild (RFW)**
* **Balanced Faces In the Wild (BFW)**

The code expects a specific directory structure for the datasets and their corresponding metadata files. Please respect the project architecture

## 🚀 Running the Evaluation

The main script for running all evaluations is `main.py`. It trains an SVM on the embeddings from a pretrained FR model and then evaluates its performance on various test sets.

### Command Line Arguments

The script accepts several arguments to configure the evaluation run:

* `--weights_path` (required): Path to the directory containing the pretrained model checkpoints (`.pt` or `.ckpt`). The script will evaluate all checkpoints found in this directory.
* `--model_arch`: The architecture of the FR model (e.g., `adaface_ir_50`).
* `--output_dir`: Directory where the output `.csv` result files will be saved.
* `--eval_type`: Specifies the task. Options are:
    * `ethny_prediction`: Evaluate ethnicity classification accuracy and fairness.
    * `gender_prediction`: Evaluate gender classification accuracy and fairness.
    * `robustness`: Evaluate the HomE robustness metric.
    * `all`: Run both `ethny_prediction` and `robustness` evaluations.
* `--exp_id`: An integer that maps to a specific training data configuration (number of identities vs. images per identity), used to reproduce the ablation studies in Table 3 of our paper.
* `--svc_kernel`: The kernel for the SVM. We used `rbf` for our main results and `linear` for ablation studies.
* `--val_dataset_list`: A comma-separated string of datasets to evaluate on (e.g., `"RFW,BFW"`).
* `--batch_size` and `--num_workers`: Standard data loading parameters.

### Example Usage

To replicate a run from our paper for ethnicity prediction and robustness using a pretrained `adaface_ir_50` model:

1. Download the weight at [https://github.com/mk-minchul/AdaFace](https://github.com/mk-minchul/AdaFace), (e.g the R50 Webface4M) and name it `models/ir_50/adaface_ir_50.ckpt` :

2. **Experiments Reproducibility**: Run the evaluation main script on BFW:

```bash
python main.py \
    --weights_path ./models/ir_50 \
    --model_arch adaface_ir_50 \
    --output_dir ./results/ \
    --eval_type all \
    --val_dataset_list "BFW" \
    --exp_id 26 \
    --svc_kernel rbf \
    --batch_size 128 \
    --num_workers 8

```
Be aware that some `eval_type` are not available for some datasets. E.g. robustness can not be estimated for RFW.

## 🧠 Model Inference
### Ethnicity Inference

To infer ethnicity labels on any datasets, you need trained SVM models. For image files (jpg, png...) that are in the `<your_dataset_path>/` folder, there are two cases:

**Retrain SVM model**. You can retrain the SVMs on WEG with your own trained extractor. You can control the number of ids and imgs/id you want to train the SVM with the parameters. This can be memory heavy, as the training script are not optimized memory-wise. The command is:

```bash
python inference.py --mode ethny --model_arch adaface_ir_50 \
       --weights_path models/ir_50/adaface_ir_50.ckpt \
       --inference_set_path <your_dataset_path> \
       --output_dir <output_path> \
       --save_model
```
   
The option `--save_model` allows to save the models in `<output_path>`.
The models `<output_path>/svc_model_ethny.pkl` and `<output_path>/label_encoder_ethny.pkl` can be moved to *e.g* `trained_svc_models/ir_50_results_model_save/`

**Run Inference using existing SVM model**. 

⚠️ Be sure to use **the same backbone weights as those used to train the SVM**. 

```bash
python inference.py --mode ethny \
       --model_arch adaface_ir_50 \
       --weights_path models/ir_50/adaface_ir_50.ckpt \
       --svc_model_path path/to/svc_model_ethny.pkl \
       --label_encoder_path path/to/label_encoder_ethny.pkl \
       --inference_set_path <your_dataset_path> \
       --output_dir <output_path> \
       --batch_size 64 \
       --num_workers 8 \
       --svm_batch_size 1000\
```
(the last three lines are optional at small scale).

We provide SVM weights for inference with trained SVM models, for the ir18 and ir50 architecture trained on WebFace4M from the adaface repository (`ir_18p` and `ir_50p` models). See the content of `trained_svc_models/`.

### Gender Inference 

To run gender inference, change the mode parameter:

```bash
python inference.py --mode gender \
       --model_arch adaface_ir_50 \
       --weights_path models/ir_50/adaface_ir_50.ckpt \
       --inference_set_path <your_dataset_path> \
       --output_dir <output_path> \
       --save_model
```
then move `<output_path>/label_encoder_gender.pkl` and `<output_path>/svc_model_gender.pkl` to `trained_svc_models/ir_50_results_model_save/`. You can now use them to get a faster inference:
```bash
python inference.py --mode gender \
       --model_arch adaface_ir_50 \
       --weights_path models/ir_50/adaface_ir_50.ckpt \
       --svc_model_path path/to/svc_model_gender.pkl \
       --label_encoder_path path/to/label_encoder_gender.pkl \
       --inference_set_path <your_dataset_path> \
       --output_dir <output_path>
```

## 🛢 Datasets and Weights
Dataset metadata (annotations) and pre-trained models/backbones are available on [this drive](https://1drv.ms/f/c/c452783a8b2f31f6/IgA2na5UI26BSZk7DbPVI5InAVrkWm69QSwGK5vU1jkU1Rk?e=kYr2Pm).
