import torch
import torchvision
from torch.utils.data import Dataset, DataLoader
import numpy as np
import math


class BigEarthNetDataset(Dataset):

    CLASSES = []   #### ToDo: die 19 Klassennamen, feste Reihenfolge
    S2_BANDS = ['B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12']
    S1_BANDS = ['VV', 'VH']

    def __init__(self):
        # Metadaten laden, filtern, self.df speichern


        # ToDo:  Liste der Patches (Metadaten) Laden
        ######## Beide Parquet-Dateien laden und zusammenfügen, wie in explore_data.py
        self.n_samples=0

        # vorher im Tutorial:
        # self.x = torch.from_numpy(xy[:, 1:])      # alle Spalten außer der ersten (0)
        # self.y = torch.from_numpy(xy[:, [0]])       # nur die erste Spalte als True Label
        # self.n_samples = xy.shape[0]

    def __getitem__(self, index):
        # ToDo:  .tif-Dateien eines Patches einlesen (alle)
        pass

    def __len__(self):
        # len(Dataset) -- Anzahl Patches in der Liste
        return self.n_samples



if __name__ == "__main__":
    dataset = BigEarthNetDataset()
    dataloader = DataLoader(dataset=dataset, batch_size=4, shuffle=True, num_workers=0)  # Im Tutorial ist ( num_workers = 2 ) - Grund unbekannt..

    # training loop
    num_epochs = 2
    total_samples = len(dataset)
    n_iterations = math.ceil(total_samples/4)

    print(total_samples, n_iterations)

    for epoch in range(num_epochs):
        for i, (inputs, labels) in enumerate(dataloader):       ### enumerate mach das Selbe wie: (inputs, labels) = next(iter(dataloader))
            # forward, backward, update
            if (i+1) % 5 == 0:
                print(f'epoch {epoch +1}/{num_epochs}, step {i+1}/{n_iterations}, inputs {inputs.shape}')