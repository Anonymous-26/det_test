# Omni-RGB Net: Design Scheme of End-to-End Object Detection Framework Based on RGB Parameterization

## 1. Design Philosophy

This project draws on the unified representation idea of generative large models in visual tasks (e.g., Vision Banana), and aims to build a minimalist, elegant end-to-end single-stage object detection framework by completely converting the heterogeneous outputs of traditional object detection (bounding box coordinates, class probabilities) into **in-domain RGB pixel-level mapping**.

Core Advantages:
1. **Complete Elimination of Dedicated Detection Head (Headless)**: Anchor-free design, no complex FPN routing, the decoder output is the final result.
2. **Fully Unified Loss Function (Unified Loss)**: Replaces the traditional combination of IoU and Focal Loss with a single pixel-level reconstruction loss.
3. **In-domain Processing**: The input is a natural image $(H \times W \times 3)$, and the output remains a standard three-channel image representation $(H \times W \times 3)$.

Engineering Implementation Requirements:
1. Design starts from the overall framework, with independent files for independent functional designs, including modules such as entry script, data loading, model loading, and accuracy evaluation.
2. Set up a configuration file for specific model configurations, including complete configuration reading and parsing functions, to realize the regulation of dataset selection (VOC, COCO, others), model component selection (ResNet, Swin, Transformer and other encoders; or other decoders; as well as output layer settings) via the configuration file.
3. Set up necessary input augmentation processes, applying data augmentation methods commonly used in conventional detection tasks.
4. Perform decoding after output, align to the standard input format of the official VOC evaluation suite, and use the standard evaluation algorithm. (If COCO is selected, use the COCO format and corresponding evaluation suite)

---

## 2. Overall Network Architecture

The network adopts a classic **Encoder-Decoder** structure, with strictly aligned input and output resolutions.

*   **Input:** $X \in \mathbb{R}^{H \times W \times 3}$ (standard RGB image, e.g., $224 \times 224 \times 3$)
*   **Encoder / Backbone:** 
    *   **Optional Implementations:** ResNet-50, ConvNeXt-T, Swin-T, MobileNetV3 (for edge-side deployment).
    *   **Function:** Extract multi-scale high-level semantic features.
*   **Decoder:**
    *   **Optional Implementations:** 
        *   *Scheme A (Minimalist):* Successive transposed convolution or bilinear upsampling combined with $3 \times 3$ convolution to restore to $H \times W$ layer by layer.
        *   *Scheme B (U-Net Style):* Introduce Skip-Connection to fuse features from each layer of the Encoder to preserve spatial details.
*   **Output Layer:**
    *   $1 \times 1$ convolution, with the number of output channels forced to 3.
    *   Activation function: `Sigmoid`, to ensure the output tensor $\hat{Y} \in [0, 1]^{H \times W \times 3}$.

---

## 3. RGB Output Space Encoding Strategy (RGB Parameterization)

We strictly constrain the geometric and positional information of object detection within the three output channels R, G, and B.

### 3.1 Detection Encoding
*   **🔴 R Channel (Red) - Center Heatmap**
    *   **Physical Meaning:** Predicts the probability that the current pixel is the geometric center of the target object.
    *   **GT Construction:** Generate a 2D Gaussian distribution at the ground truth center point $(cx, cy)$.
    *   **Formula:** $Y_{R}(x,y) = \exp(-\frac{(x-cx)^2 + (y-cy)^2}{2\sigma^2})$, where $\sigma$ is adaptive to the object size.
*   **🟢 G Channel (Green) - Normalized Width**
    *   **Physical Meaning:** The relative width of the target object.
    *   **GT Construction:** $Y_{G}(x,y) = \frac{W_{real}}{W_{image}}$. Assigned only within the Gaussian radius of the target center point, with the background area set to 0.
*   **🔵 B Channel (Blue) - Normalized Height**
    *   **Physical Meaning:** The relative height of the target object.
    *   **GT Construction:** $Y_{B}(x,y) = \frac{H_{real}}{H_{image}}$. The assignment range is consistent with the G channel.
*   Multi-class: **Channel Expansion Method**: Slightly relax the "three-channel" constraint, output $\hat{Y} \in [0, 1]^{H \times W \times (C+2)}$. The first $C$ channels are the center heatmaps for each class, and the last 2 channels are the shared global width and height predictions.

---

## 4. Unified Loss Function Design

Abandon the complex BBox regression loss in traditional detection tasks.

### 4.1 Basic Loss: Pixel-level Reconstruction
Directly calculate the difference between the predicted RGB tensor and the Ground Truth RGB tensor:
$$ L_{MSE} = \frac{1}{N} \sum_{i,j} \left( \hat{Y}_{RGB}(i,j) - Y_{RGB}(i,j) \right)^2 $$
*(Note: $L_1$ Loss / MAE can also be used to obtain sharper edge response.)*

### 4.2 Weighted Heatmap Loss
Since the number of background pixels in the image is far more than that of target center pixels, direct use of MSE will lead to the weakening of the center points. A penalized MSE or Focal Loss variant can be introduced for the R channel (center heatmap):
$$ L_{Center} = \sum_{i,j} \begin{cases} (1 - \hat{Y}_R(i,j))^\alpha \log(\hat{Y}_R(i,j)) & \text{if } Y_R(i,j) = 1 \\ (1 - Y_R(i,j))^\beta (\hat{Y}_R(i,j))^\alpha \log(1 - \hat{Y}_R(i,j)) & \text{otherwise} \end{cases} $$
Overall loss: $L = \lambda_1 L_{Center} + \lambda_2 L_{MSE(G, B)}$

---

## 5. Inference & Reverse Decoding Process

No complex post-processing (e.g., IoU-based NMS) is required in the inference phase, and the decoding is extremely fast.

1. **Network Forward Propagation:** Obtain the predicted tensor $\hat{Y} \in [0, 1]^{H \times W \times 3}$.
2. **Center Extraction:**
   * Extract the R channel feature map $\hat{Y}_R$.
   * Apply $3 \times 3$ 2D max pooling (`MaxPool2D`) with a stride of 1 and padding of 1.
   * Find the pixel coordinates $(cx, cy)$ where $\hat{Y}_R == \text{MaxPool2D}(\hat{Y}_R)$ and the value is greater than the confidence threshold (e.g., $0.3$). This step is equivalent to an ultra-fast version of NMS.
3. **Size Recovery:**
   * For each detected center $(cx, cy)$, read its values in the G channel and B channel:
     * $W_{pred} = \hat{Y}_G(cx, cy) \times W_{image}$
     * $H_{pred} = \hat{Y}_B(cx, cy) \times H_{image}$
4. **BBox Generation:** Obtain the final detection box $[cx - W/2, cy - H/2, cx + W/2, cy + H/2]$.