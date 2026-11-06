EE3703 Project Group 01
Electronic Component Detection: A Comparison of Faster R-CNN and YOLO

Asher Tan Shih, Choy Wayne, Liu Jiaquan, Saiful Imran


1. PROJECT STRUCTURE
--------------------
Demo_Project_Group_01.zip contains the following four files:

  Demo_Video.mp4            Inference of both detectors on the 50 original
                            test images, followed by our GUI demonstration.
  FasterRCNN_Project.ipynb  Data preprocessing, model configuration, training
                            and inference for our custom Faster R-CNN.
  YOLO_Project.ipynb        Data preprocessing, model configuration, training
                            and inference for our custom YOLOv8-style detector.
  README.txt                This file.

Both detectors use an ImageNet-pretrained ResNet-50 backbone, and detect three
classes: LED, resistor and capacitor. Our dataset contains 650 images, divided
into 560 training, 40 validation and 50 test images, where the test set consists
entirely of original photographs. All images are resized to 640 x 640.

YOLO_Project.ipynb follows the order: setup, dataset, model, loss, inference,
evaluation metric, training, hyperparameter optimisation, test-set evaluation
and component counting.

FasterRCNN_Project.ipynb first writes its source files (model.py, data.py,
train.py and so on), followed by data checks, hyperparameter optimisation,
training curves, test-set evaluation, error analysis and the inventory check.
Training is disabled by default (RUN_TRAINING = False), with the original
training logs preserved in the outputs.

Both notebooks are saved with their outputs visible. Notably, the dataset and
model weights are not in the ZIP, so re-running the notebooks requires them.


2. DEPENDENCIES
---------------
Both notebooks use Python 3.12 and run in Jupyter. First install a CUDA-enabled
torch and torchvision pair matching your GPU driver, followed by the remaining
packages:

  Both notebooks            numpy, pillow, matplotlib, scipy, scikit-learn
  YOLO_Project.ipynb        opencv-python-headless, pandas
  FasterRCNN_Project.ipynb  pyyaml, pycocotools, nbformat

The notebooks were run on PyTorch 2.15.0 (YOLO) and PyTorch 2.6.0 with
torchvision 0.21.0 (Faster R-CNN). Training uses an NVIDIA A100 GPU with 40 GB
of memory, while inference speed is benchmarked on an NVIDIA T4 GPU.


3. SUMMARY OF FINDINGS
----------------------
Results on the 50 original test images:

  Metric                       YOLO        Faster R-CNN
  --------------------------------------------------------
  mAP@0.5                      0.9957      0.9909
  mAP@0.5:0.95                 0.5876      0.5247
  Precision                    0.9918      0.9919
  Recall                       0.9529      0.9569
  F1-score                     0.9720      0.9741
  Exact inventory accuracy     74%         76%
  Mean inference latency       15.3 ms     29.95 ms
  Frames per second            65.5        33.39
  Total parameters             30.89 M     41.31 M

Taking a look at the table, we observe that both detectors exceed our proposed
target of mAP@0.5 >= 0.65. YOLO achieves slightly higher mAP@0.5 and higher
mAP@0.5:0.95 for every class, indicating more accurately localised detections
overall, along with faster inference and a smaller model. On the other hand,
Faster R-CNN achieves marginally higher precision, recall, F1-score and
inventory accuracy. However, this corresponds to only one additional correct
detection and one additional correct inventory across the 50 test images.

Notably, neither detector assigns a matched detection to an incorrect class on
the test set, hence the remaining errors are missed components or unmatched
predictions. Further, both detectors produce at least one incorrect count in
roughly a quarter of the test images, showing that a high average precision
alone does not establish reliable counting.

We also observe that validation mAP@0.5 is lower, at 0.8572 for YOLO and 0.8824
for Faster R-CNN, possibly since the validation set mixes publicly sourced and
original images. Hence, the test scores should be interpreted in the context of
this difference and the limited number of images in each partition.

Lastly, our YOLO achieves validation scores close to those of fine-tuned YOLOv8s
and YOLO11s (mAP@0.5 of 0.8572, compared with 0.8763 and 0.8525 respectively),
but requires substantially more parameters and inference time.

Note: Both detectors use the same AP, matching and counting functions, with
thresholds selected on validation: 0.55 (YOLO) and 0.87 (Faster R-CNN) for
precision, recall and F1-score, and 0.42 and 0.90 for inventory accuracy. The
latencies are measured on the same type of NVIDIA A100 GPU, but in separate
sessions and with different timing procedures, so they are only indicative.

Please refer to Report_Project_Group_01.pdf for the full details.
