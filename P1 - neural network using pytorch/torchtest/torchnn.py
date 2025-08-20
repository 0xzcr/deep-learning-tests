#import dependencies
import torch
from PIL import Image
from torch import nn, save, load  #contains most of the nn classes
from torch.optim import Adam  #imports our optimiser
from torch.utils.data import DataLoader   #needed to load dataset from pytorch
from torchvision import datasets
from torchvision.transforms import ToTensor #converts images to tensors that work with pytorch

#---------get data-------------
train = datasets.MNIST(root='data', download = True, train=True, transform=ToTensor())
dataset = DataLoader(train, 32) #segregate images into batches of 32 images
#------------------------------

#-------image classifier for neural network-----
class ImageClassifier(nn.Module):
    def __init__(self):
        super(ImageClassifier,self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, 32, (3,3)),
            nn.ReLU(),
            nn.Conv2d(32, 64, (3,3)),
            nn.ReLU(),
            nn.Conv2d(64, 64, (3,3)),
            nn.ReLU(),
            nn.Flatten(),    #shaving off 2 pixels from row and coloumn layer on one side per layer
            nn.Linear(64*(28-6)*(28-6), 10), # layers, so 28-6 
        )

    def forward(self, x):
        return self.model(x)
    
#-----instance of the neural network, loss, optimizer
clf = ImageClassifier().to('mps')  
opt = Adam(clf.parameters(), lr = 1e-3)
loss_fn = nn.CrossEntropyLoss()


#-------training flow for the network-------
if __name__ == "__main__" :

    # for epoch in range(10):  #training for 10 epochs
    #     for batch in dataset:
    #         X,y = batch
    #         X,y = X.to("mps"), y.to("mps")
    #         yhat = clf(X)
    #         loss = loss_fn(yhat,y)

    #         #apply backprop
    #         opt.zero_grad()
    #         loss.backward()
    #         opt.step()
    #     print(f"Epoch : {epoch} loss is {loss.item()}")

    # with open('model_state.pt', 'wb') as f:
    #     save(clf.state_dict(), f)

    #----execute for prediction-----#
    model_path = "/Users/umangsharma/Documents/github clones/p2c-deep-learning/P1 - neural network using pytorch/torchtest/model_state.pt"
    with open(model_path, 'rb') as f: 
        clf.load_state_dict(load(f))  

    img = img = Image.open("/Users/umangsharma/Documents/github clones/p2c-deep-learning/P1 - neural network using pytorch/torchtest/img_1.jpg")
    img_tensor = ToTensor()(img).unsqueeze(0).to('mps')

    print(torch.argmax(clf(img_tensor)))
