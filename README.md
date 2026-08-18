# Object Detection with Quantization

This project was conducted under the guidance of Professor Tzi-Dar Chiueh at National Taiwan University (NTU).

This project applies quantization-aware training (QAT) to a MobileNetV1-based SSD object detection model on the Pascal VOC dataset (20 categories), targeting both INT8 and SD4 formats to reduce model size and inference latency.

---

## INT8 QAT Simulation

The INT8 QAT model places `self.quant` and `self.dequant` at the beginning and end of the SSD model, with `qconfig` and `fake_quantize` applied during training. Both FP32 and Int8 QAT models were trained for 30 epochs on Pascal VOC 2007 + 2012, then evaluated on the VOC2007 test set (4,952 images). Per-class average precision (AP) for all 20 categories:

<p align="center">
  <img src="figures/FP32 training.png" width="32%">
  <img src="figures/QAT training.png" width="32%">
</p>
<p align="center"><em>Per-class AP: FP32 (left) and Int8 QAT (right)</em></p>

The FP32 model achieves a mAP of 0.548, while the Int8 QAT model reaches 0.507—a drop of 7.48%. The largest degradation appears in boat (−9.12%) and cow (−9.65%), whereas bicycle, car, and motorbike remain nearly unchanged. Both models perform best on cat (FP32: 0.763, QAT: 0.708) and worst on pottedplant (FP32: 0.249, QAT: 0.206).

Demo detection results on test images, with FP32 on the left and Int8 QAT on the right:

<p align="center">
  <img src="figures/FP32 demo1.png" width="34%">
  <img src="figures/QAT demo1.png" width="34%">
</p>
<p align="center"><em>Detection results: FP32 (left) and Int8 QAT (right)</em></p>

The Int8 QAT model achieves approximately **16× faster inference** (0.024 s vs. 0.396 s). The detection results show that the quantized model maintains high precision in identifying objects across all 20 VOC categories.

---

## SD4 QAT Simulation

### Float SD4 Format

Float SD4 format represents weights using a 3-bit exponent and SD4 mantissa groups, requiring only one partial product per multiplication—enabling multiplier-less convolution. The architecture processes 3×3 kernels through a five-stage pipeline: partial product generation, alignment, adder tree, normalization, and subnormal handling:

<p align="center">
  <img src="figures/Float SD4.png" width="30%">
</p>
<p align="center"><em>Float SD4 number representation and PE architecture</em></p>

### Format Conversion

The INT8 fake-quantized checkpoint is converted to an SD4-compatible format using three key functions: `quantization.convert` transforms the fake-quantized weights into the target format, the FPGA wrapper adapts the model structure for hardware deployment, and `model.calibrate` fine-tunes quantization parameters for the KV260 device.

### KV260 Deployment

The converted model runs on the Xilinx KV260 FPGA board. While the final accuracy is not yet ideal, the inference time on KV260 is faster than the Colab CPU environment, demonstrating the potential of FPGA-based acceleration for quantized object detection.
