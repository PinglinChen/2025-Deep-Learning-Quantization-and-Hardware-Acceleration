from __future__ import print_function
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR

import os
import matplotlib
#os.environ.pop("MPLBACKEND", None)
#matplotlib.use('agg') 
import matplotlib.pyplot as plt

from tqdm import tqdm
import sys
import numpy as np
from torch.quantization import QuantStub, DeQuantStub
# from utils import progress_bar
from torch.autograd import Variable

import time

import warnings

import sys
sys.path.insert(0,'..')
from int_quantization import observer, mappings, fake_quantize

print(torch.__version__)

int_act_fake_quant = fake_quantize.default_fake_quant
log_weight_fake_quant_per_channel = fake_quantize.default_per_channel_log_weight_fake_quant
log_weight_fake_quant_per_tensor  = fake_quantize.default_log_weight_fake_quant


log4_per_channel_config = torch.quantization.QConfig(activation=int_act_fake_quant, weight=log_weight_fake_quant_per_channel)
log4_per_tensor_config  = torch.quantization.QConfig(activation=int_act_fake_quant, weight=log_weight_fake_quant_per_tensor)

class LeNet5(nn.Module):
  def __init__(self):
    super(LeNet5, self).__init__()
    self.layer1 = nn.Sequential(
      nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=0),
      nn.BatchNorm2d(6),
      nn.ReLU(),
      nn.MaxPool2d(kernel_size = 2, stride = 2))
    self.layer2 = nn.Sequential(
      nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0),
      nn.BatchNorm2d(16),
      nn.ReLU(),
      nn.MaxPool2d(kernel_size = 2, stride = 2))
    self.fc = nn.Linear(16*4*4, 120)
    self.relu = nn.ReLU()
    self.fc1 = nn.Linear(120, 84)
    self.relu1 = nn.ReLU()
    self.fc2 = nn.Linear(84, 10)

  def forward(self, x):
    out = self.layer1(x)
    out = self.layer2(out)
    out = out.reshape(out.size(0), -1)
    out = self.fc(out)
    out = self.relu(out)
    out = self.fc1(out)
    out = self.relu1(out)
    out = self.fc2(out)
    return out

class Net_quant(nn.Module):
    def __init__(self):
        super(Net_quant, self).__init__()
        self.quant = torch.quantization.QuantStub()
        self.dequant = torch.quantization.DeQuantStub()
        self.body = LeNet5()

    def forward(self, x):
        x = self.quant(x)
        x = self.body(x)
        output = self.dequant(x)
        return output


def train(args, model, device, train_loader, optimizer, epoch):
    model.train()
    train_loss, correct = 0, 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.cross_entropy(output, target)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
        if batch_idx % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))
            if args.dry_run:
                break
    return train_loss / len(train_loader.dataset), 100. * correct / len(train_loader.dataset)


def test(model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction='sum').item()  # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)

    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))

    return test_loss, 100. * correct / len(test_loader.dataset)


def main():
    # Training settings
    parser = argparse.ArgumentParser(description='PyTorch MNIST Example')
    parser.add_argument('--batch-size', type=int, default=128, metavar='N',
                        help='input batch size for training (default: 64)')
    parser.add_argument('--test-batch-size', type=int, default=1000, metavar='N',
                        help='input batch size for testing (default: 1000)')
    parser.add_argument('--epochs', type=int, default=10, metavar='N',
                        help='number of epochs to train (default: 10)')
    parser.add_argument('--retrain-epochs', type=int, default=3, metavar='N',
                        help='number of epochs to train (default: 3)')
    parser.add_argument('--lr', type=float, default=1.0, metavar='LR',
                        help='learning rate (default: 1.0)')
    parser.add_argument('--gamma', type=float, default=0.7, metavar='M',
                        help='Learning rate step gamma (default: 0.7)')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='disables CUDA training')
    parser.add_argument('--dry-run', action='store_true', default=False,
                        help='quickly check a single pass')
    parser.add_argument('--seed', type=int, default=1, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--log-interval', type=int, default=10, metavar='N',
                        help='how many batches to wait before logging training status')
    parser.add_argument('--save-model', action='store_true', default=False,
                        help='For Saving the current Model')
    args = parser.parse_args()
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    # torch.use_deterministic_algorithms(True)


    torch.manual_seed(args.seed)
    np.random.seed(1)

    device = torch.device("cuda" if use_cuda else "cpu")

    train_kwargs = {'batch_size': args.batch_size}
    test_kwargs = {'batch_size': args.test_batch_size}
    if use_cuda:
        cuda_kwargs = {'num_workers': 1,
                       'pin_memory': True,
                       'shuffle': True}
        train_kwargs.update(cuda_kwargs)
        test_kwargs.update(cuda_kwargs)

    transform=transforms.Compose([
        transforms.ToTensor()
        ])

    ## need to modify data path here
    dataset1 = datasets.MNIST("/home/user2/data/MNIST/", train=True, download=True,
                       transform=transform)
    dataset2 = datasets.MNIST("/home/user2/data/MNIST/", train=False, download=True,
                       transform=transform)
    train_loader = DataLoader(dataset1,**train_kwargs)
    test_loader = DataLoader(dataset2, **test_kwargs)

    ### train FP32
    model = LeNet5().to(device)
    optimizer = optim.Adadelta(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)
    train_losses, train_accs, test_losses, test_accs = [], [], [], []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train(args, model, device, train_loader, optimizer, epoch)
        test_loss, test_acc = test(model, device, test_loader)
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        test_losses.append(test_loss)
        test_accs.append(test_acc)
        print(f"Epoch {epoch+1}: Train Loss {train_loss:.6f}, Train Acc {train_acc:.2f}%, Test Loss {test_loss:.6f}, Test Acc {test_acc:.2f}%")
        scheduler.step()

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, args.epochs+1), train_losses, label='Train Loss')
    plt.plot(range(1, args.epochs+1), test_losses, label='Test Loss')
    plt.legend()
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title("Loss")
    plt.subplot(1, 2, 2)
    plt.plot(range(1, args.epochs+1), train_accs, label='Train Acc')
    plt.plot(range(1, args.epochs+1), test_accs, label='Test Acc')
    plt.legend()
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title("Accuracy")
    plt.show()

    torch.save(model.state_dict(), "mnist_test_FP32.pt")

    ### post-quant
    model = LeNet5().to(device)
    model.load_state_dict(torch.load("mnist_test_FP32.pt"))

    test_loss, test_acc = test(model, device, test_loader)
    print("Final FP32 accuracy = ", test_acc/100)

    model.qconfig = log4_per_channel_config
    torch.quantization.prepare(model, inplace=True)
    model.eval()
    test_loss, test_acc = test(model, device, test_loader)
    # torch.quantization.convert(model, mapping= mappings.LOG_MODULE_MAPPING, inplace=True)

    print("FloatSD4 accuracy after post quant = ", test_acc/100)


    ### retrain model
    model.train()
    torch.quantization.prepare_qat(model, inplace=True)

    train_losses2, train_accs2, test_losses2, test_accs2 = [], [], [], []

    for epoch in range(1, args.retrain_epochs + 1):
        train_loss, train_acc = train(args, model, device, train_loader, optimizer, epoch)
        train_losses2.append(train_loss)
        train_accs2.append(train_acc)
        model.apply(fake_quantize.disable_observer)
        test_loss, test_acc = test(model, device, test_loader)
        test_losses2.append(test_loss)
        test_accs2.append(test_acc)
        model.apply(fake_quantize.enable_observer)
        print(f"Epoch {epoch+1}: Train Loss {train_loss:.6f}, Train Acc {train_acc:.2f}%, Test Loss {test_loss:.6f}, Test Acc {test_acc:.2f}%")
        scheduler.step()

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, args.retrain_epochs+1), train_losses2, label='Train Loss')
    plt.plot(range(1, args.retrain_epochs+1), test_losses2, label='Test Loss')
    plt.legend()
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title("Loss")
    plt.subplot(1, 2, 2)
    plt.plot(range(1, args.retrain_epochs+1), train_accs2, label='Train Acc')
    plt.plot(range(1, args.retrain_epochs+1), test_accs2, label='Test Acc')
    plt.legend()
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title("Accuracy")
    plt.show()

    model.cpu()
    model.eval()

    torch.quantization.convert(model, mapping= mappings.LOG_MODULE_MAPPING, inplace=True)
    torch.save(model.state_dict(), "mnist_test.pt")

if __name__ == '__main__':
    main()
