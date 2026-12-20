# Cov19_Classification
Classifying chest CTs on Covid-19.

## Disclaimer
This project is strictly for educational, research and portfolio purposes. The included model as well as the application are not medical devices and must not be used for clinical diagnosis, screening, triage or treatment!

## Model Architecture
The model architecture is the ResNet-34 architecture proposed in the paper "Deep Residual Learning for Image Recognition" by He et al. (initially released on [arxiv](https://arxiv.org/abs/1512.03385) in 2015 and published in [IEEE CVPR 2016](https://www.computer.org/csdl/proceedings-article/cvpr/2016/8851a770/12OmNxvwoXv)).

## Dataset
I use the **CT Scans for COVID-19 Classification** dataset for training.
The dataset is not included in this repository and must be downloaded separately.
It contains the original CTs scans and preprocessed CTs scans, the latter are used for the training in this project.
The CT scans are divided into three classes:
- "pCT" - Positive (4001 CTs)
- "nCT" - Negative (9979 CTs)
- "NiCT" - No Information (5705 CTs)


### Dataset Source
* Title: CT Scans for COVID-19 Classification
* Uploader: Abu Zahid Bin Aziz (azaemon)
* Platform: Kaggle
* URL: https://www.kaggle.com/datasets/azaemon/preprocessed-ct-scans-for-covid19
* Licence: [Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

### Original Source
Ning, W. et al. (2020) iCTCF: an integrative resource of chest computed tomography images and clinical features of patients with COVID-19 pneumonia. [Europe PMC](https://europepmc.org/article/ppr/ppr141530)

## Usage
### Application
To start the local running application, run **ui.py**. In the window paste a local path to a .jpg image and click predict.
The model then classifies the image and returns the class and its probability.

### Model Training
To train a new model, run **train.py**. It allows you to specify the momentum, learning rate and the number of epochs to train.
The path to the dataset must be provided in a .env separately as "DATA_PATH_ORG". The data is copied into a new directory with a directory train, test and val.
The path where the data split is supposed to be stored must also be provided in the .env file as "DATA_PATH".

### Provided Model
The model provided is the "rn34_0.1_0.9_50" model. Although only one model is provided, the evaluation was done on multiple different models.
The evaluation can be found in the file "model_weights/model_losses/Evaluation.md"