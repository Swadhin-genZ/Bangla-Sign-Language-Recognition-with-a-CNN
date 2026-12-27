# Bangla Sign Language Recognition with a CNN

A convolutional neural network built from scratch in PyTorch that recognises the 38 hand signs of the Bangla Sign Language alphabet from a photo.


https://github.com/user-attachments/assets/465b42d6-8fe7-4a3d-b38d-0448c0cfaefb



![Sample signs from the dataset](docs/samples.jpg)

## Results

| Measure | Value |
| --- | --- |
| Test accuracy | **91.3%** (1,007 of 1,103 images correct) |
| Best validation accuracy | 92.54% |
| Classes | 38 |
| Parameters | 2,429,446 (about 9.3 MB) |

![Training curves](docs/training-curves.png)

<details>
<summary>Confusion matrix on the test set</summary>

![Confusion matrix](docs/confusion-matrix.png)
</details>

<details>
<summary>Some of the 96 images the model got wrong</summary>

![Wrong predictions](docs/mistakes.jpg)
</details>

Many mistakes are between signs with a similar hand shape, such as class 12 (ঘ) read as 36 (ং), or 15 (ছ) read as 3 (উ/ঊ).

## The model

```
Image 3 x 256 x 256
  -> 5 convolution blocks (32, 64, 128, 256, 256 filters)
     each block: [Conv 3x3 -> BatchNorm -> ReLU] x 2 -> MaxPool
  -> global average pooling
  -> Linear 256 -> ReLU -> Dropout 0.3 -> Linear 38
```

| Setting | Value |
| --- | --- |
| Optimiser | AdamW, learning rate 0.001, weight decay 1e-4 |
| Schedule | cosine annealing down to 1e-5 |
| Epochs / batch size | 50 / 32 |
| Training | mixed precision on a Kaggle GPU, seed 42 |
| Split | 8,685 train / 1,086 validation / 1,103 test |

## Run it

1. Download the RSBdSL38 dataset from [Mendeley Data](https://data.mendeley.com/datasets/tgvmb2jsdb/2) and unzip it.
2. Install the packages:

   ```bash
   pip install torch torchvision torchsummary matplotlib seaborn scikit-learn notebook
   ```

3. Open `Customized_CNN_model.ipynb`, set `data_root` in the second cell to the folder that holds `train`, `val` and `test`, and run all cells. A GPU is strongly recommended.

## Limits and next steps

- The split is random, so photos of the same signer can appear in both training and test. Accuracy on people the model has never seen is likely to be lower. The dataset also has a signer-independent split, which is the next thing to test.
- The model reads single photos of static signs, not video or full sentences.
- Data augmentation and an attention block are good next experiments.

## Dataset credit

RSBdSL38 by Saad Ahmed and Md Khalid Syfullah, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The sample pictures above come from it, resized.
Paper: *Toward Deployable Bangla Sign Language Recognition with Expert-Validated Data and a Lightweight Attention-Based Model*, [arXiv:2608.06252](https://arxiv.org/abs/2608.06252).

## Author

Md. Rashedul Islam Shadhin, BSc in Computer Science and Engineering, American International University-Bangladesh. Built for the Computer Vision and Pattern Recognition course.
