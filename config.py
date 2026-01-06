# Configuration for COCO captioning project
TRAIN_IMAGES_DIR = "data/train2017"
VAL_IMAGES_DIR   = "data/val2017"
TRAIN_ANN_FILE   = "data/annotations/captions_train2017.json"
VAL_ANN_FILE     = "data/annotations/captions_val2017.json"

EPOCHS       = 5
BATCH_SIZE   = 128
EMBED_SIZE   = 256
HIDDEN_SIZE  = 512
NUM_LAYERS   = 1
LEARNING_RATE = 1e-3
FREQ_THRESHOLD = 5
NUM_WORKERS   = 4

CHECKPOINT_DIR = "checkpoints"
SAVE_EVERY_EPOCH = True
