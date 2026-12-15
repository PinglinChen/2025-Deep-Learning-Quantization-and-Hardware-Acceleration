# Object Detection with Quantization

This project was conducted under the guidance of Professor Tzi-Dar Chiueh at National Taiwan University (NTU).

This project applies **quantization-aware training (QAT)** to a **MobileNetV1-based SSD** object detection model on the Pascal VOC dataset (20 categories), targeting both INT8 and SD4 formats to reduce model size and inference latency.

---

## INT8 QAT Simulation

The INT8 QAT model places `self.quant` and `self.dequant` at the beginning and end of the SSD model, with `qconfig` and `fake_quantize` applied during training. Both FP32 and Int8 QAT models were trained for 30 epochs on Pascal VOC 2007 + 2012, then evaluated on the VOC2007 test set (4,952 images). Per-class average precision (AP) for all 20 categories:

<p align="center">
  <img src="figures/FP32 training.png" width="24%">
  <img src="figures/QAT training.png" width="24%">
</p>
<p align="center"><em>Per-class AP: FP32 (left) and Int8 QAT (right)</em></p>

Int8 QAT shrinks the model **3.8×** (38.0 MB to 10.0 MB) while retaining **92.5% of the FP32 baseline mAP** (0.507 vs. 0.548). The largest drops appear in boat (−9.12%) and cow (−9.65%), whereas bicycle, car, and motorbike remain nearly unchanged. Both models perform best on cat and worst on pottedplant.

Demo detection results on test images, with FP32 on the left and Int8 QAT on the right:

<p align="center">
  <img src="figures/FP32 demo1.png" width="34%">
  <img src="figures/QAT demo1.png" width="34%">
</p>
<p align="center"><em>Detection results: FP32 (left) and Int8 QAT (right)</em></p>

In a single-image test, the Int8 QAT model ran in 0.024 s vs. 0.396 s for FP32. The detection results show that the quantized model produces comparable detection quality across all 20 VOC categories.

---

## SD4 QAT Simulation

### Float SD4 Format

The Float SD4 format represents weights using a 3-bit exponent and SD4 mantissa groups. This allows only one partial product per multiplication, enabling multiplier-less convolution.

<p align="center">
  <img src="figures/Float SD4.png" width="30%">
</p>
<p align="center"><em>Float SD4 number representation</em></p>

### Format Conversion

The INT8 fake-quantized checkpoint is converted to an SD4-compatible format using three key functions: `quantization.convert` transforms the fake-quantized weights into the target format, the FPGA wrapper adapts the model structure for hardware deployment, and `model.calibrate` fine-tunes quantization parameters for the KV260 device.

### KV260 Deployment

The converted model runs on the Xilinx KV260 FPGA board. While the final accuracy is not yet ideal, the inference time on KV260 is **faster than the Colab CPU environment**, demonstrating the potential of FPGA-based acceleration for quantized object detection.
