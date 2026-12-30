# AI-Assisted Post-Disaster Infrastructure Assessment

Semantic segmentation of drone imagery taken after Hurricane Michael. The model labels every pixel of an aerial photo to support a preliminary assessment of damage and road access. A Streamlit dashboard runs the model on uploaded images.

## Results

U-Net with an ImageNet-pretrained ResNet-34 encoder, evaluated on the RescueNet **test set** at 1024 × 1024.

**Mean IoU: 0.571** (11 classes, including background)

| Class | IoU | Class | IoU |
|---|---|---|---|
| Background | 0.804 | Vehicle | 0.572 |
| Water | 0.778 | Road, clear | 0.706 |
| Building, no damage | 0.578 | Road, blocked | 0.213 |
| Building, medium damage | 0.450 | Tree | 0.769 |
| Building, major damage | 0.433 | Pool | 0.423 |
| Building, total destruction | 0.561 | | |

### Colour key

| Colour | RGB | Class |
|---|---|---|
| Black | (0, 0, 0) | Background |
| Cyan | (61, 230, 250) | Water |
| Dusty pink | (180, 120, 120) | Building, no damage |
| Yellow | (235, 255, 7) | Building, medium damage |
| Orange | (255, 184, 6) | Building, major damage |
| Red | (255, 0, 0) | Building, total destruction |
| Magenta | (255, 0, 245) | Vehicle |
| Grey | (140, 140, 140) | Road, clear |
| Olive | (160, 150, 20) | Road, blocked |
| Bright green | (4, 250, 7) | Tree |
| Dark blue | (0, 101, 140) | Pool |

### Sample predictions

Left to right: photo, true mask, prediction. These examples were chosen because they contain blocked roads, the hardest class.

![Sample prediction 1](docs/prediction_1.png)
![Sample prediction 2](docs/prediction_2.png)

## Dataset

[RescueNet](https://arxiv.org/abs/2202.12361) (Rahnemoonfar, Chowdhury and Murphy): 4,494 high-resolution UAV images with the official train, validation and test splits (3,595 training images).

- Images were taken from the [Kaggle copy](https://www.kaggle.com/datasets/yaroslavchyrko/rescuenet).
- Labels are the 11-class colour masks. The masks in the Kaggle copy use a different 12-class scheme without the clear/blocked road distinction, so they were not used.
- The dataset is not included in this repository.

## Method

- Each photo and mask is resized as a whole to 1024 × 1024 (bilinear for photos, nearest-neighbour for masks).
- Training uses 512 × 512 crops with rotations and flips. Crops are often centred on less common classes.
- Loss: cross-entropy + Dice. Optimiser: AdamW (learning rate 3e-4) with a cosine schedule.
- 20 epochs, batch size 8, mixed precision, on a Google Colab T4 GPU.
- The checkpoint with the best validation mIoU is evaluated on the test set.

### Experiments

| Model | Training data | Validation mIoU |
|---|---|---|
| U-Net from scratch, 256 × 256 | 100 images | 0.182 |
| U-Net + ResNet-34 | 100 images | 0.448 |
| U-Net + ResNet-34 | Full dataset | 0.565 |

The validation sets and settings differ between rows, so treat the comparison as approximate.

## Run the dashboard

Requires Python 3.10 or newer.

1. Download `best.pth` from this repository's Releases page.
2. Place it at `drone_damage_assessment_dashboard/model/best.pth`.
3. From the repository root:

```bash
cd drone_damage_assessment_dashboard
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The dashboard shows the predicted mask, an overlay, the share of pixels in each class and the test metrics. It runs without a GPU, only more slowly.

## Reproduce the training

In Colab with a GPU runtime, upload the two scripts from `training/`, mount Google Drive, unzip the colour masks and run:

```python
!pip install segmentation-models-pytorch
import kagglehub
path = kagglehub.dataset_download("yaroslavchyrko/rescuenet")

from train_full import train
model = train(f"{path}/RescueNet", "/content/colormasks",
              "/content/drive/MyDrive/rescuenet_11class")
```

Checkpoints are saved to Drive after every epoch, and rerunning the call resumes training.

## Project structure

```
├── drone_damage_assessment_dashboard/
│   ├── app.py
│   ├── requirements.txt
│   ├── model/
│   └── utils/
├── training/
│   ├── drone_damage_assessment.ipynb
│   ├── rescuenet_pipeline.py
│   └── train_full.py
├── docs/
└── README.md
```

## Limitations

- **Blocked roads are unreliable.** Sand-covered roads are often missed, and clean-looking stretches of blocked roads are often marked as clear.
- The model was trained on imagery from one hurricane, so it may perform worse on other places, disasters or cameras.
- Predicted pixel shares are not damage severity scores.
- Assessment history lasts only for the current session.
- This is a student project for preliminary assessment, not for operational rescue decisions.
