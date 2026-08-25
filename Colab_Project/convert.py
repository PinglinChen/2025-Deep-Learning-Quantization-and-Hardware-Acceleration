import torch
from vision.ssd.mobilenetv1_ssd import create_mobilenetv1_ssd_qat

torch.backends.quantized.engine = 'qnnpack'
import DLA
from DLA.qconfig import QConfig
from DLA.cpu import fake_quantize
from DLA.cpu.quant import quantization
import DLA.quantization_mappings as mappings

net = create_mobilenetv1_ssd_qat(21, is_test=True)

net.qconfig = QConfig(activation=fake_quantize.default_int8_act_fake_quant,
						    weight=fake_quantize.default_log4_weight_fake_quant,
						    io_mode='native', backend='FPGA')

print('Inserting fake quantize...')
quantization.prepare_qat(net, inplace=True)

net.load_state_dict(torch.load("models/mb1-ssd-qat-Epoch-20-Loss-4.299660694196028.pth", map_location='cpu'), strict=False)
net.cpu()
net.eval()
quantization.convert(net, mapping=mappings.DEFAULT_STATIC_QUANT_FPGA_MODULE_MAPPINGS, inplace=True)

net = DLA.fpga.nn.FPGA_wrapper(net)
print(net)

inputs = torch.randn(1, 3, 300, 300)
net.calibrate(inputs, file_name='models/mobilenet_v1_qat.bin', verbose=False)
print(net)
torch.save(net.state_dict(), "fpga_qat.pt")
