import argparse
import warnings
from collections import OrderedDict

import flwr as fl
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from torchvision.transforms import Compose, Normalize, ToTensor
from tqdm import tqdm
from skimage.restoration import denoise_wavelet
import time

# #############################################################################
# 1. Regular PyTorch pipeline: nn.Module, train, test, and DataLoader
# #############################################################################
warnings.filterwarnings("ignore", category=UserWarning)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def to_device(data, device):
    if isinstance(data, (list,tuple)):
        return [to_device(x, device) for x in data]
    return data.to(device, non_blocking=True)

class Autoencoder(nn.Module):
    def __init__(self, in_size, latent_size):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_size, int(in_size/2)),
            nn.ReLU(True),
            nn.Linear(int(in_size/2), int(in_size/4)),
            nn.ReLU(True),
            nn.Linear(int(in_size/4), latent_size),
            nn.ReLU(True)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, int(in_size/4)),
            nn.ReLU(True),
            nn.Linear(int(in_size/4), int(in_size/2)),
            nn.ReLU(True),
            nn.Linear(int(in_size/2), in_size),
            nn.Sigmoid()
        )
  
    def training_step(self, batch):
        z = self.encoder(batch)
        out = self.decoder(z)
        loss = nn.MSELoss()(out, batch)
        return loss

    def validation_step(self, batch):
        z = self.encoder(batch)
        out = self.decoder(z)
        loss = nn.MSELoss()(out, batch)
        return {'val_loss': loss}
        
    def validation_epoch_end(self, outputs):
        batch_losses = [x['val_loss'] for x in outputs]
        epoch_loss = torch.stack(batch_losses).mean()
        return {'val_loss': epoch_loss.item()}

    def epoch_end(self, epoch, result):
        print("Epoch [{}], val_loss: {:.4f}".format(epoch, result['val_loss']))

def evaluate(model, val_loader):
    outputs = [model.validation_step(to_device(batch, DEVICE)) for [batch] in val_loader]
    return model.validation_epoch_end(outputs)

def train(epochs, model, train_loader, val_loader, opt_func=torch.optim.AdamW):
    history = []
    optimizer = opt_func(list(model.encoder.parameters()) + list(model.decoder.parameters()))
    for epoch in range(epochs):
        start = time.time()
        for [batch] in train_loader:
            batch = to_device(batch, DEVICE)
            loss = model.training_step(batch)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        result = evaluate(model, val_loader)
        model.epoch_end(epoch, result)
        history.append(result)
        end = time.time()
        print(end - start)
    return history


def test(model, test_loader):
    results = []
    with torch.no_grad():
        for [batch] in test_loader:
            batch = to_device(batch, DEVICE)
            z = model.encoder(batch)
            reconstructed = model.decoder(z)
            results.append(nn.MSELoss()(out, batch))
    return torch.stack(results).mean()
            # results.append(torch.mean((batch - reconstructed)**2, axis=1))
    # return sum(results) / len(results)


def load_data(partition_id):
    
    TIMESTAMP_FIELD = "timestamp"
    DROP_FIELD = ["P1_PIT01_HH","P1_PP01AD","P1_PP01AR","P1_PP01BD","P1_PP01BR","P1_PP02D","P1_PP02R","P1_SOL01D","P1_SOL03D","P1_STSP","P2_Emerg","P2_OnOff","P2_RTR","P2_TripEx","P2_VTR01","P2_VTR02","P2_VTR03","P2_VTR04","P3_LH01","P3_LL01"]
    # if(partition_id == 0):
    # elif(partition_id == 1):
    #     fds = pd.read_csv("./hai-23.05/hai-train2.csv")
    # elif(partition_id == 2):
    #     fds = pd.read_csv("./hai-23.05/hai-train3.csv")
    # elif(partition_id == 3):
    #     fds = pd.read_csv("./hai-23.05/hai-train4.csv")
    if(partition_id == 0):
        fds = pd.read_csv("./seperated_data/_9_clients_horizontal/part1.csv")
    elif(partition_id == 1):
        fds = pd.read_csv("./seperated_data/_9_clients_horizontal/part2.csv")
    elif(partition_id == 2):
        fds = pd.read_csv("./seperated_data/_9_clients_horizontal/part3.csv")
    elif(partition_id == 3):
        fds = pd.read_csv("./seperated_data/_9_clients_horizontal/part4.csv")
    elif(partition_id == 4):
        fds = pd.read_csv("./seperated_data/_9_clients_horizontal/part5.csv")
    elif(partition_id == 5):
        fds = pd.read_csv("./seperated_data/_9_clients_horizontal/part6.csv")
    elif(partition_id == 6):
        fds = pd.read_csv("./seperated_data/_9_clients_horizontal/part7.csv")
    elif(partition_id == 7):
        fds = pd.read_csv("./seperated_data/_9_clients_horizontal/part8.csv")
    else:
        fds = pd.read_csv("./seperated_data/_9_clients_horizontal/part9.csv")

    FINAL_COLUMNS = fds.columns.drop([TIMESTAMP_FIELD])
    FINAL_COLUMNS = FINAL_COLUMNS.drop(DROP_FIELD)
    fds = fds[FINAL_COLUMNS]
    fds.reset_index(drop=True,inplace=True)
    
    TAG_MIN = fds[FINAL_COLUMNS].min()
    TAG_MAX = fds[FINAL_COLUMNS].max()

    def normalize(df):
        ndf = df.copy()
        for c in df.columns:
            if TAG_MIN[c] == TAG_MAX[c]:
                ndf[c] = df[c] - TAG_MIN[c]
            else:
                ndf[c] = (df[c] - TAG_MIN[c]) / (TAG_MAX[c] - TAG_MIN[c])
        return ndf

    fds = normalize(fds)

    def dataframe_DN(df):
        temp = pd.DataFrame(df)

        for colnam in FINAL_COLUMNS[:3]:
            temp[colnam] = denoise_wavelet(df[colnam], method='BayesShrink',  sigma=0.1)
            #temp[colnam] = denoise_wavelet(df[colnam], method='VisuShrink', wavelet_levels=3, sigma=0.1)
        for colnam in FINAL_COLUMNS[3:]:
            temp[colnam] = denoise_wavelet(df[colnam], method='BayesShrink',  sigma=0.4)
            #temp[colnam] = denoise_wavelet(df[colnam], method='VisuShrink', wavelet_levels=3, sigma=0.1) 
        return temp

    fds = dataframe_DN(fds)
    fds = fds.ewm(alpha=0.9).mean()

    trainIndexes = list(range(0,int(len(fds)*0.8)))
    testIndexes = list(range(int(len(fds)*0.8),len(fds)))

    trainData = fds[0:int(len(fds)*0.8)]
    trainData.reset_index(drop=True,inplace=True)

    testData = fds[int(len(fds)*0.8):len(fds)]
    testData.reset_index(drop=True,inplace=True)

    window_size=12
    windows_normal_train = trainData.values[np.arange(window_size)[None, :] + np.arange(trainData.shape[0]-window_size)[:, None]]
    windows_normal_test = testData.values[np.arange(window_size)[None, :] + np.arange(testData.shape[0]-window_size)[:, None]]
    
    BATCH_SIZE =  7919
    N_EPOCHS = 100
    hidden_size = 100

    w_size=windows_normal_train.shape[1]*windows_normal_train.shape[2]
    z_size=windows_normal_train.shape[1]*hidden_size
    
    trainloaderDataset = TensorDataset(torch.from_numpy(windows_normal_train).float().view(([windows_normal_train.shape[0],w_size])))
    trainloader = DataLoader(trainloaderDataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    testloaderDataset = TensorDataset(torch.from_numpy(windows_normal_test).float().view(([windows_normal_test.shape[0],w_size])))
    testloader = DataLoader(testloaderDataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    return trainloader, testloader, w_size, z_size

# #############################################################################
# 2. Federation of the pipeline with Flower
# #############################################################################

# Get partition id
parser = argparse.ArgumentParser(description="Flower")
parser.add_argument(
    "--partition-id",
    choices=[0, 1, 2, 3, 4, 5, 6, 7, 8],
    required=True,
    type=int,
    help="Partition of the dataset divided into 9 iid partitions created artificially.",
)
partition_id = parser.parse_args().partition_id

# Load model and data
trainloader, testloader, w_size, z_size = load_data(partition_id=partition_id)
net = Autoencoder(w_size, z_size).to(DEVICE)

# Define Flower client
class FlowerClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in net.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(net.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        net.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        train(1, net, trainloader, testloader)
        return self.get_parameters(config={}), len(trainloader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss = evaluate(net, testloader)["val_loss"]
        return float(loss), len(testloader.dataset), {"loss": float(loss)}


# Start Flower client
fl.client.start_client(
    server_address="127.0.0.1:8080",
    client=FlowerClient().to_client(),
)

torch.save({
    'encoder': net.encoder.state_dict(),
    'decoder': net.decoder.state_dict()
    }, "./nine_clients_200_rounds/federated-learn-9clients-200round-" +str(partition_id) + ".pth")