import os
import numpy as np
import random
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr

from models import SERWav2Vec, SERVGGish, SERVGGishSep
from dataset import IEMOCAPVAD
from utils import ccc_loss, concordance_correlation_coefficient

def train_model(model, train_loader, val_loader, optimizer, epochs, saved_path='', mode='joint',label_idx=0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    best_ccc, best_ccc_v, best_ccc_a = -1, -1, -1
    best_iter = -1

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            predictions = model(features)

            if mode == 'sep':
                loss = ccc_loss(labels[:,label_idx].unsqueeze(1), predictions)
            else:
                v_loss = ccc_loss(labels[:,0], predictions[:,0])
                a_loss = ccc_loss(labels[:,1], predictions[:,1])
                loss =  v_loss + a_loss  
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0
        y_true, y_pred = [], []
        with torch.no_grad():
            for features, labels in val_loader:
                features, labels = features.to(device), labels.to(device)
                predictions = model(features)

                if mode =='sep':
                    loss = ccc_loss(labels[:,label_idx].unsqueeze(1), predictions)
                    y_pred.append(predictions.cpu().numpy())
                    y_true.append(labels[:,label_idx].unsqueeze(1).cpu().numpy())
                    
                else:
                    v_loss = ccc_loss(labels[:,0], predictions[:,0])
                    a_loss = ccc_loss(labels[:,1], predictions[:,1])
                    loss =  v_loss + a_loss 
                    
                    y_pred.append(predictions.cpu().numpy())
                    y_true.append(labels.cpu().numpy())
                
                val_loss += loss.item()


        val_loss /= len(val_loader)
        
        y_true = np.vstack(y_true)
        y_pred = np.vstack(y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))


        if mode =='sep':
            pearson_corr, _ = pearsonr(y_true[:,0], y_pred[:,0]) 

            y_true = torch.tensor(y_true)
            y_pred = torch.tensor(y_pred)
            ccc = concordance_correlation_coefficient(y_true[:,0], y_pred[:,0]) 

            label_name = "Valence" if label_idx==0 else "Arousal"
            save_name = "best_v_model.pt" if label_idx==0 else "best_a_model.pt"
                
            print(f"[{label_name}] Epoch {epoch}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val MSE: {rmse:.4f}, Pearson_V: {pearson_corr:.4f},   CCC: {ccc:.4f},  ")

            if ccc > best_ccc :
                torch.save(model.state_dict(), os.path.join(saved_path, save_name))
                best_ccc= ccc
                best_iter = epoch

        else:
            pearson_corr_v, _ = pearsonr(y_true[:,0], y_pred[:,0]) 
            pearson_corr_a, _ = pearsonr(y_true[:,1], y_pred[:,1])

            y_true = torch.tensor(y_true)
            y_pred = torch.tensor(y_pred)
            ccc_v = concordance_correlation_coefficient(y_true[:,0], y_pred[:,0]) 
            ccc_a = concordance_correlation_coefficient(y_true[:,1], y_pred[:,1])
            
            print(f"Epoch {epoch}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val MSE: {rmse:.4f}, Pearson_V: {pearson_corr_v:.4f},  Pearson_A: {pearson_corr_a:.4f}, CCC_V: {ccc_v:.4f},  CCC_A: {ccc_a:.4f},")

            if ccc_v > best_ccc_v and (ccc_v+ccc_a > best_ccc_a+best_ccc_v):
                torch.save(model.state_dict(), os.path.join(saved_path, "best_model.pt"))
                best_ccc_v, best_ccc_a = ccc_v, ccc_a
                best_iter = epoch



def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset_path', type=str, default='../')
    parser.add_argument('--model_type', type=str, choices=['wav2vec', 'wav2vec-l', 'vggish'], default='wav2vec')
    parser.add_argument('--mode', type=str, choices=['joint', 'sep'], default='joint')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--num_epochs', type=int, default=30)
    parser.add_argument('--saved_path', type=str, default='./output/continous_output/exp/')

    args = parser.parse_args()

    os.makedirs(args.saved_path, exist_ok=True)

    train_session = ('1','2','3','4')
    test_session = ('5')

    train_dataset = IEMOCAPVAD(args.dataset_path, train_session, model_type=args.model_type)
    test_dataset = IEMOCAPVAD(args.dataset_path, test_session, model_type=args.model_type)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    if args.mode == 'joint':
        if args.model_type == "wav2vec":
            model = SERWav2Vec(input_dim=768)
        elif args.model_type == 'wav2vec-l':
            model  = SERWav2Vec(input_dim=1024)
        else:
            model = SERVGGish()
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.learning_rate, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.1)

        train_model(model, train_loader, test_loader, optimizer, args.num_epochs, args.saved_path)

    else:
        model_v = SERVGGishSep()
        model_a = SERVGGishSep()
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model_v.parameters()), lr=args.learning_rate, weight_decay=1e-5)  # train all layers   
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.1)
        
        optimizer2 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model_a.parameters()), lr=args.learning_rate, weight_decay=1e-5)  # train all layers   
        scheduler2 = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer2, patience=5, factor=0.1)
        
        print("Training for Valence ...")
        train_model(model_v, train_loader, test_loader, optimizer, args.num_epochs, args.saved_path, mode=args.mode, label_idx=0)
        print('-'*60)
        print('Training for Arousal ...')
        train_model(model_a, train_loader, test_loader, optimizer2, args.num_epochs, args.saved_path, mode=args.mode, label_idx=1)

if __name__ == "__main__":
    main()


