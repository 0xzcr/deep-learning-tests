"""
A small convolutional network for MNIST digits.

    python torchnn.py train            # 10 epochs, saves model_state.pt
    python torchnn.py evaluate         # accuracy on the 10,000 test images
    python torchnn.py predict img_1.jpg

MNIST downloads into ./data on first use. Runs on Apple GPU (mps), CUDA or CPU.
"""

import sys
from pathlib import Path

import torch
from PIL import Image
from torch import load, nn, save  # contains most of the nn classes
from torch.optim import Adam  # imports our optimiser
from torch.utils.data import DataLoader  # needed to load dataset from pytorch
from torchvision import datasets
from torchvision.transforms import ToTensor  # converts images to tensors that work with pytorch

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "model_state.pt"
DATA_DIR = HERE / "data"


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


DEVICE = pick_device()


# -------image classifier for neural network-----
class ImageClassifier(nn.Module):
    def __init__(self):
        super(ImageClassifier, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, 32, (3, 3)),
            nn.ReLU(),
            nn.Conv2d(32, 64, (3, 3)),
            nn.ReLU(),
            nn.Conv2d(64, 64, (3, 3)),
            nn.ReLU(),
            nn.Flatten(),  # each 3x3 conv shaves 1 pixel off every side, so 28 -> 22 after three
            nn.Linear(64 * (28 - 6) * (28 - 6), 10),
        )

    def forward(self, x):
        return self.model(x)


def mnist(train):
    """train=True: the 60,000 training images; False: the 10,000 test images."""
    return datasets.MNIST(root=str(DATA_DIR), download=True, train=train, transform=ToTensor())


def train_one_epoch(clf, opt, loss_fn, batches):
    for X, y in batches:
        X, y = X.to(DEVICE), y.to(DEVICE)
        loss = loss_fn(clf(X), y)

        # apply backprop
        opt.zero_grad()
        loss.backward()
        opt.step()
    return loss.item()


def train(epochs=10):
    clf = ImageClassifier().to(DEVICE)
    opt = Adam(clf.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    batches = DataLoader(mnist(train=True), batch_size=32, shuffle=True)  # batches of 32 images
    for epoch in range(epochs):
        loss = train_one_epoch(clf, opt, loss_fn, batches)
        print(f"Epoch : {epoch} loss is {loss}")
    with open(MODEL_PATH, "wb") as f:
        save(clf.state_dict(), f)


def load_model():
    clf = ImageClassifier().to(DEVICE)
    with open(MODEL_PATH, "rb") as f:
        clf.load_state_dict(load(f, map_location=DEVICE))
    return clf.eval()


@torch.no_grad()
def evaluate():
    clf = load_model()
    correct = 0
    test_set = mnist(train=False)
    for X, y in DataLoader(test_set, batch_size=500):
        correct += (clf(X.to(DEVICE)).argmax(dim=1) == y.to(DEVICE)).sum().item()
    print(f"test accuracy: {correct / len(test_set):.2%} ({correct}/{len(test_set)})")


@torch.no_grad()
def predict(image_path):
    clf = load_model()
    img = Image.open(image_path).convert("L")  # grayscale, 28x28 like MNIST
    img_tensor = ToTensor()(img).unsqueeze(0).to(DEVICE)
    print(f"{Path(image_path).name}: {torch.argmax(clf(img_tensor)).item()}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "evaluate"
    if command == "train":
        train()
    elif command == "evaluate":
        evaluate()
    elif command == "predict":
        predict(sys.argv[2] if len(sys.argv) > 2 else HERE / "img_1.jpg")
    else:
        print(__doc__)
