# COCO Image Captioning (PyTorch)

CNN (ResNet50) + LSTM model for image captioning using MS COCO dataset.

## Setup
```
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt')"
```

## COCO Download
Download train2017, val2017, and annotations from:
https://cocodataset.org/#download

Place files like this:
```
data/
  train2017/
  val2017/
  annotations/
    captions_train2017.json
    captions_val2017.json
```

## Train
```
python train.py
```

## Inference
```
python generate.py --image path/to/image.jpg --checkpoint checkpoints/epoch5.pth
```
