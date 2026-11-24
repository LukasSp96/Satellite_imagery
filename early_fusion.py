# Satellite Imagery

# Netz für die Early Fusion Variante:
# alle Bänder (S2 + S1) werden als Kanäle gestapelt und gemeinsam in EIN ResNet18 gegeben.

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import models
from torchmetrics import MetricCollection
from torchmetrics.classification import MultilabelAveragePrecision, MultilabelF1Score

from dataset import BigEarthNetDataset

import time
import copy
import os


MODALITIES = ('s2', 's1')       # ('s2', 's1') = Early Fusion, ('s2',) / ('s1',) = Baselines
BATCH_SIZE = 32
NUM_EPOCHS = 4
LEARNING_RATE = 0.0001
NUM_CLASSES = 19

# Overfitting-Test: nur 64 Train-Patches -> Train-Loss muss gegen 0 gehen, sonst steckt ein Fehler im Code
OVERFIT_TEST = False

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_WORKERS = 4

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')   # in .gitignore


def train_model(model, criterion, optimizer, scheduler, dataloaders, dataset_sizes, num_epochs=25):
    since = time.time()

    # Multi-Label-Metriken (wie im reBEN-Paper: AP und F1, jeweils macro und micro)
    # macro = Mittel über die Klassen (jede Klasse zählt gleich), micro = über alle Einzelentscheidungen
    metrics = MetricCollection({
        'mAP_macro': MultilabelAveragePrecision(num_labels=NUM_CLASSES, average='macro'),
        'mAP_micro': MultilabelAveragePrecision(num_labels=NUM_CLASSES, average='micro'),
        'F1_macro':  MultilabelF1Score(num_labels=NUM_CLASSES, average='macro'),     # Schwelle 0.5
        'F1_micro':  MultilabelF1Score(num_labels=NUM_CLASSES, average='micro'),
    }).to(DEVICE)

    best_model_wts = copy.deepcopy(model.state_dict())
    best_map = 0.0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs-1}')
        print('-' * 10)

        # Each epoch has a training and validation phase
        for phase in ['train', 'validation']:
            if phase == 'train':
                model.train()   # Set model to training mode
            else:
                model.eval()    # Set model to evaluate mode

            running_loss = 0.0

            # Iterate over data.
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)

                # forward pass
                # track history only if in train
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)                   # Logits [B, 19]
                    loss = criterion(outputs, labels)         # BCEWithLogitsLoss enthält das Sigmoid selbst

                    # backward + optimize only if in training phase
                    if phase == 'train':
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()

                # statistics
                running_loss += loss.item() * inputs.size(0)

                probabilities = torch.sigmoid(outputs)        # Wahrscheinlichkeit pro Klasse, unabhängig voneinander
                # detach: Rechengraph nicht mitspeichern | int: Metriken erwarten Labels als 0/1-Ganzzahlen
                metrics.update(probabilities.detach(), labels.int())

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            results = metrics.compute()
            metrics.reset()             # WICHTIG: sonst mischen sich Train- und Validation-Werte

            print(f"{phase:10s} Loss: {epoch_loss:.4f}  "
                  f"mAP macro/micro: {results['mAP_macro']:.4f}/{results['mAP_micro']:.4f}  "
                  f"F1 macro/micro: {results['F1_macro']:.4f}/{results['F1_micro']:.4f}")

            # deep copy the model
            if phase == 'validation' and results['mAP_macro'] > best_map:
                best_map = results['mAP_macro'].item()
                best_model_wts = copy.deepcopy(model.state_dict())

        print()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best validation mAP (macro): {best_map:.4f}')

    # load best model weights
    model.load_state_dict(best_model_wts)
    return model

#########################################################################
###                                                                   ###
###    Transfer Learning: Fine-Tuning                                 ###
###    Vortrainiertes ResNet18 (ImageNet), ALLE Schichten trainierbar ###
###    conv1 neu (12 statt 3 Kanäle), fc neu (19 Klassen)             ###
###                                                                   ###
#########################################################################

if __name__ == "__main__":

    #########################################################################
    ###                     Dataset Loading                               ###
    #########################################################################

    sets = ['train', 'validation']
    image_datasets = {
        x: BigEarthNetDataset(split=x, modalities=MODALITIES) for x in sets
    }
    in_channels = len(image_datasets['train'].band_names)   # 12, 10 oder 2, je nach MODALITIES

    if OVERFIT_TEST:
        image_datasets['train'] = Subset(image_datasets['train'], range(64))

    dataloaders = {
        x: DataLoader(image_datasets[x], batch_size=BATCH_SIZE, shuffle=(x == 'train'),
                      num_workers=NUM_WORKERS, persistent_workers=True) for x in sets
    }
    dataset_sizes = {x: len(image_datasets[x]) for x in sets}
    print(f'Modalitäten: {MODALITIES}, {in_channels} Kanäle, Train {dataset_sizes["train"]}, Val {dataset_sizes["validation"]}')

    #########################################################################
    ###                      Model Definition                             ###
    #########################################################################

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    #### KEIN FREEZING: Satellitenbilder unterscheiden sich stark von ImageNet-Fotos,
    #### daher lernt das ganze Netz mit (Fine-Tuning statt Feature Extraction)

    # Original: Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False) -> nur die Eingangskanäle ändern
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)

    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, NUM_CLASSES)   ### Requires_grad = True by default

    model.to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # scheduler
    step_lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)  # Alle 7 Epochen wird die Learning rate mit Gamma multipliziert

    model = train_model(model=model, criterion=criterion, optimizer=optimizer, scheduler=step_lr_scheduler,
                        dataloaders=dataloaders, dataset_sizes=dataset_sizes, num_epochs=NUM_EPOCHS)

    #########################################################################
    ###                      Bestes Modell speichern                      ###
    #########################################################################

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(OUTPUT_DIR, f"early_fusion_{'_'.join(MODALITIES)}.pth")
    torch.save(model.state_dict(), save_path)
    print(f'Gespeichert: {save_path}')
