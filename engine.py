import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.nn import CrossEntropyLoss
from torch.utils.data import dataset
import torch

# CropGuard — CNN Architecture
# ResBlock + CNN_ResBlock defined below
# Training code commented out — models already saved in /models
# To retrain: uncomment the training section and run directly




class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.conv1 = nn.Conv2d(channels, channels, padding=1, kernel_size=3)

        self.conv2 = nn.Conv2d(channels, channels, padding=1, kernel_size=3)

        self.relu = nn.ReLU()

    def forward(self, x):
        x_ = x.clone()

        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)

        x = x + x_
        return x

class CNN_ResBlock(nn.Module):
    def __init__(self, nlabels):
        super().__init__()
        self.nlabels = nlabels

        self.conv1 = nn.Conv2d(3, 20, kernel_size=3, stride = 2) #224 -> 112

        self.bn1 = nn.BatchNorm2d(20)

        self.res1 = ResBlock(20)

        self.maxpool = nn.MaxPool2d(kernel_size=3,stride = 2) #112 -> 56, below -28 -> 14

        self.conv2 = nn.Conv2d(20, 40, padding = 1, stride = 2, kernel_size=3) #56 -> 28

        self.res2 = ResBlock(40)

        self.conv3 = nn.Conv2d(40, 80, kernel_size=3, padding=1, stride=2) #14 -> 7

        self.bn2 = nn.BatchNorm2d(80)

        self.res3 = ResBlock(80)

        self.relu = nn.ReLU()

        self.lin1 = nn.Linear(80*7*7, self.nlabels*100)

        self.lin2 = nn.Linear(self.nlabels*100, self.nlabels)

    def forward(self, x):
        samples = x.shape[0]

        x = self.bn1(self.conv1(x))
        x = self.relu(self.res1(x))
        x = self.maxpool(x)

        x = self.relu(self.conv2(x))
        x = self.maxpool(self.res2(x))
        x = self.relu(x)

        x = self.bn2(self.conv3(x))
        x = self.relu(x)
        x = self.relu(self.res3(x))

        x = x.reshape((samples, -1))

        x = self.relu(self.lin1(x))
        x = self.lin2(x)



        return x
'''

x_img = torch.load(r'tensor_data/Rice_images.pt')
x_lab = torch.load(r'tensor_data/Rice_labels.pt')

torch.manual_seed(40)
perm = torch.randperm(x_img.size(0))
x_img = x_img[perm]
x_lab = x_lab[perm]



#res = model(x_img)
#print(res)
last_samples = x_img.shape[0] - 100

train_img = x_img[:last_samples, :, :, :]
test_img = x_img[last_samples:, :, :, :]

train_lab = x_lab[:last_samples]
test_lab = x_lab[last_samples:]
label_map = {0 : 'Bacterial Leaf Blight',1 : 'Brown Spot',2 : 'False Smut',3 : 'Healthy',4 : 'Leaf Blast',
             5 : 'Sheath Blight',6 : 'Tungro'}



#torch.save(train_img, 'training_data/rice_img_train.pt')
#torch.save(train_lab, 'training_data/rice_lab_train.pt')

#torch.save(test_img, 'testing_data/rice_img_test.pt')
#torch.save(test_lab, 'testing_data/rice_lab_test.pt')

#torch.save(label_map, 'label_map/rice_lab_map.pt')


#print(test_img.shape)
#print(train_img.shape)

nlabels = len(x_lab.unique())
model = CNN_ResBlock(nlabels)
loss_fun = CrossEntropyLoss()
optim = optim.Adam(model.parameters(), lr = 0.001)

for i in list(range(0,len(train_img),100)):
    print(i,'->', i+99)
    cur_img = train_img[i:i + 100, :, :, :]
    cur_lab = train_lab[i:i+100]

    for epoch in range(epoch := 25):
        pred = model(cur_img)

        loss = loss_fun(pred, cur_lab)
        #print(loss.item())
        print(epoch,'-', f"{loss.item():.20f}")
        optim.zero_grad()

        loss.backward()

        optim.step()

    pred = model(test_img)
    pred_lab = torch.argmax(pred, dim = 1)
    actual = test_lab
    #print(pred_lab)
    #print(actual)
    print((pred_lab == actual).sum())


#torch.save(model.state_dict(), 'models/rice_model.pt')

new_model = CNN_ResBlock(nlabels)
new_model.load_state_dict(torch.load('models/rice_model.pt'))
new_model.eval()

pred = torch.argmax(new_model(test_img), dim=1)

#print((pred == test_lab).sum())


'''


