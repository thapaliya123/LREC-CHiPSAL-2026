<div align="center">
<p align="center">
  <img src="./fig/pipeline.png" height=400 width=700/>
</p>
</div>
<div align="center">
<h1>eGrantha.ai@CHiPSAL 2026: Stochastic Image Captioning for Robust Hate Speech Detection in Low-Resource Nepali Memes</h1>
</div>


_Accepted at **CHiPSAL 2026**,  the Second Workshop on Challenges in Processing South Asian Languages, to be held as part of the 15th **Biennial Language Resources and Evaluation Conference (LREC 2026)**_

## Abstract
>UPDATING...

## 📝 Dataset
Before proceeding please ensure required datasets are downloaded and placed inside the **_datasets_** directory, structured as follows:

```bash
./datasets
├── train_images/
├── val_images/
├── test_images/
├── train.csv
├── val.csv
├── index_text_test.csv
```

You can download the datasets for Subtask A from Google Drive. More details are provided in [chipsal26-memes](https://github.com/therealthapa/chipsal26-memes?tab=readme-ov-file) repository.

## 🚀 Installation
> To set up the environment, clone the repository and follow the steps using [UV](https://docs.astral.sh/uv/):

#### Using UV:
```bash
git clone https://github.com/thapaliya123/LREC-CHiPSAL-2026.git
uv sync
```

## Gemini API ![Gemini](https://img.shields.io/badge/Gemini-AI-blue)
Make sure you set `GEMINI_API_KEY` enviroment variables in order to access Gemini models via the Google Generative AI API. 

### ✨ Caption Generation:
You can generate the contextually rich descriptive captions of train, valid, and test splits of competition datasets using provide scripts compatible with Gemini Variants (2.x|3.x). Make sure you adjust necessary path in `scripts/caption_gemini.sh` file based on training, valid, or test splits.  

```bash
bash scripts/caption_gemini.sh
```


### 🏁 Gemini Baseline: Zero-Shot Classification
Execute the below bash script in order to perform zero-shot classification baseline Gemini API.

```bash
bash scripts/predict_gemini.sh # Zero-shot classification using Gemini API
```


## 💻 Training
You can run the training script using two scenarios; 1) Unimodal text-only pipeline using OCR-extracted or generated captions meme text or , 2) Multimodal Early-fusion technique incorporating transformer based text-encoder and vision-transformer (ViT).

Before running and training script, make sure required datasets are placed inside the datasets directory, and `DATA_PATH` is updated in the [scripts](scripts/)


```bash
bash scripts/train_text.sh # Unimodal: Text-only Pipleine

bash scripts/train_vision_text.sh # Multimodal: Early-fusion
```


## 🔬 Testing
Before running the testing script,make sure required datasets are placed inside the datasets directory, and `DATA_PATH` is updated in the [scripts](scripts/). Also, run the training pipeline and obtain the trained model to perform the inference on test split.

```bash
bash scripts/predict_text.sh #text-only modality

bash scripts/predict_vision_text.sh # early-fusion modality
```


## 📚 Citation
**_Will release later_**


_eGrantha.ai@2026_
