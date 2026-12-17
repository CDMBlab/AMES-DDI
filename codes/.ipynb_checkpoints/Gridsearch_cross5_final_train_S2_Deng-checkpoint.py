# -*- coding: utf-8 -*-
from datetime import datetime
import time 
import argparse
import copy
import torch
from torch import optim
from sklearn import metrics
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score,accuracy_score,recall_score,precision_score,cohen_kappa_score
import os
import sys
import random
#from hyperopt import fmin, tpe, hp, STATUS_OK, Trials, partial
import torch.utils.data as Data
from model.grid_cross5_model_S2_deng import model_S0

import pickle
import dgl
import csv
#from data_preprocessing import create_graph_data,drug_to_mol_graph,BipartiteData,get_bipartite_graph
from torch_geometric.data import Batch
from gridsearch_deng_S2_data_helper import construct_graph, get_kg

from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")
from ltf_loss import LTFConfig, build_ltf_loss
from event_label_graph import build_event_label_graph_regularizer
import torch.nn.functional as F

zhongzi = 1
torch.manual_seed(zhongzi)
torch.cuda.manual_seed(zhongzi)
torch.cuda.manual_seed_all(zhongzi)
random.seed(zhongzi)
np.random.seed(zhongzi)
torch.backends.cudnn.deterministic = True  # 保证每次训练的结果一致
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def do_compute_metrics(probas_pred, target):
    y_pred_train1 = []
    y_label_train = np.array(target)
    y_label_train=y_label_train.reshape((-1))
    y_pred_train = np.array(probas_pred).reshape((-1, 65))
    for i in range(y_pred_train.shape[0]):
        a = np.max(y_pred_train[i])
        for j in range(y_pred_train.shape[1]):
            if y_pred_train[i][j] == a:
                y_pred_train1.append(j)
                break

    y_pred_train1=np.array(y_pred_train1).reshape((-1))
    acc = accuracy_score(y_label_train, y_pred_train1)
    f1_score1 = f1_score(y_label_train, y_pred_train1, average='macro')
    recall1 = recall_score(y_label_train, y_pred_train1, average='macro')
    precision1 = precision_score(y_label_train, y_pred_train1, average='macro')
    kappa = cohen_kappa_score(y_label_train, y_pred_train1)
    aaa=y_pred_train1
    bbb=y_label_train

    return acc, f1_score1, recall1,precision1,kappa,aaa,bbb


def generate_drugfeatures(drug1s,drug2s,morgen,alignn,mol):
    drug1_morgen = morgen[drug1s.long()]
    drug2_morgen = morgen[drug2s.long()]
    drug1_alignn = alignn[drug1s.long()]
    drug2_alignn = alignn[drug2s.long()]
    drug1_mol = mol[drug1s.long()]
    drug2_mol = mol[drug2s.long()]

    return drug1_morgen,drug2_morgen,drug1_alignn,drug2_alignn,drug1_mol,drug2_mol

def train(model, train_data_loader, index,l,dim,c, test_data_loader,loss_fn,  optimizer, n_epochs, device, scheduler=None, eslg_regularizer=None, eslg_lambda=0.0, eslg_logit_gamma=0.0):
    print('Starting training at', datetime.today())

    src, dst, rel, hr2eid, rt2eid = construct_graph(index)
    graph = get_kg(src, dst, rel, device)

    best_f1 = -1
    contrastive_weight = 0.01  #0.03 Weight for contrastive loss

    for i in range(1, n_epochs+1):
        start = time.time()
        train_loss = 0
        train_ce_loss = 0
        train_contrastive_loss = 0
        train_eslg_loss = 0

        train_probas_pred = []
        train_ground_truth = []

        model.train()
        for batch in train_data_loader:

            drug1s, drug2s,labels= batch

            # Forward with contrastive learning
            outs, _, contrastive_loss, mixed_labels, lam = model(
                drug1s, drug2s, graph, drug1s, drug2s,
                labels=labels, return_contrastive=True
            )

            # Compute main loss (with mixup if applied)
            if mixed_labels is not None:
                # Soft label loss for mixup
                log_probs = F.log_softmax(outs, dim=1)
                ce_loss = -(mixed_labels * log_probs).sum(dim=1).mean()
            else:
                ce_loss = loss_fn(outs, labels)

            # ESLG: semantic label graph regularization over DDI event labels
            if eslg_regularizer is not None and eslg_lambda > 0:
                semantic_targets = mixed_labels if mixed_labels is not None else labels
                eslg_loss = eslg_regularizer(outs, semantic_targets)
                ce_loss = ce_loss + float(eslg_lambda) * eslg_loss
                train_eslg_loss += eslg_loss.item() * outs.shape[0]

            # Total loss
            loss = ce_loss
            if contrastive_loss is not None:
                loss = loss + contrastive_weight * contrastive_loss
                train_contrastive_loss += contrastive_loss.item() * outs.shape[0]

            outs=outs.detach().cpu().numpy()
            labels=labels.detach().cpu().numpy()
            train_probas_pred.append(np.array(outs))
            train_ground_truth.append(labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * outs.shape[0]
            train_ce_loss += ce_loss.item() * outs.shape[0]

        train_loss /= len(train_ground_truth)
        train_ce_loss /= len(train_ground_truth)
        train_contrastive_loss /= len(train_ground_truth)
        train_eslg_loss /= len(train_ground_truth)

        with torch.no_grad():
            train_probas_pred = np.concatenate(train_probas_pred)
            train_ground_truth = np.concatenate(train_ground_truth)

            train_acc, train_f1, train_recall,train_precision,kappa,_,_ = do_compute_metrics(train_probas_pred, train_ground_truth)

            # if scheduler:
            scheduler.step()


            test_probas_pred=[]
            test_ground_truth=[]
            val_drug1s = []
            val_drug2s = []
            for batch in test_data_loader:

                drug1s, drug2s, labels,simdrug1s,simdrug2s  = batch
                outs,_= model(drug1s, drug2s, graph,simdrug1s,simdrug2s)
                if eslg_regularizer is not None and eslg_logit_gamma > 0:
                    outs = eslg_regularizer.diffuse_logits(outs, gamma=eslg_logit_gamma)

                probas_pred = outs.detach().cpu().numpy()
                labels = labels.detach().cpu().numpy()
                test_probas_pred.append(np.array(probas_pred))
                test_ground_truth.append(labels)
                val_drug1s.append(drug1s.detach().cpu().numpy())
                val_drug2s.append(drug2s.detach().cpu().numpy())

            test_probas_pred = np.concatenate(test_probas_pred)
            test_ground_truth = np.concatenate(test_ground_truth)
            val_drug1s = np.concatenate(val_drug1s).reshape((-1))
            val_drug2s = np.concatenate(val_drug2s).reshape((-1))
            test_acc, test_f1, test_recall, test_precision, test_kappa, predlabls,truelabels = do_compute_metrics(test_probas_pred,test_ground_truth)
            if best_f1 < train_f1:
                best_f1 = train_f1
                torch.save(model.state_dict(), 'S2_MGFF_DDIMDL_cross' + str(dim)+str(l)+str(c)+str(index) + '.pkl')
                print('model saved')
                predlabls += 1
                truelabels += 1
                concatenated = np.concatenate(
                    (val_drug1s[:, np.newaxis], val_drug2s[:, np.newaxis], truelabels[:, np.newaxis],
                     predlabls[:, np.newaxis]),
                    axis=1)
                # 保存到CSV文件
                #np.savetxt('MGFF_S2_label_results' + str(index) + '.csv', concatenated, delimiter=',')
                # 将每一折的结果保存到同一个CSV文件中
                #with open('S2_MGFF_gridvalid_nomol_results.csv', 'a') as f:
                    #f.write(f"{index},{l},{dim},{c},{test_acc}, {test_f1}, {test_recall}, {test_precision}, {test_kappa}\n")

        print(f'Epoch: {i} ({time.time() - start:.4f}s), train_loss: {train_loss:.4f}, ce_loss: {train_ce_loss:.4f}, contrastive: {train_contrastive_loss:.4f}, eslg: {train_eslg_loss:.4f}, train_acc: {train_acc:.4f}')
        print("test:", test_acc, test_f1, test_recall, test_precision, test_kappa)


######################### Parameters ######################
parser = argparse.ArgumentParser(description="Parser for DDI")

parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
parser.add_argument('--n_epochs', type=int, default=35, help='num of epochs')
parser.add_argument('--weight_decay', type=float, default=5e-4)
parser.add_argument('--zhongzi', type=int, default=1)
parser.add_argument('--batchsize', type=int, default=128)#256

# ---- LTF: Long-Tail Friendly Learning ----
parser.add_argument('--ltf_loss_type', type=str, default='logit_adjusted', help='ce | cb_ce | cb_focal | logit_adjusted')
parser.add_argument('--ltf_cb_beta', type=float, default=0.9999, help='Class-balanced beta')
parser.add_argument('--ltf_focal_gamma', type=float, default=2.0, help='Focal gamma')
parser.add_argument('--ltf_focal_alpha_max', type=float, default=3.0, help='Clamp alpha for cb_focal stability')
parser.add_argument('--ltf_la_tau', type=float, default=0.01, help='Logit-adjusted tau')

# ---- ESLG: DDI event semantic label graph regularization ----
parser.add_argument('--use_eslg', type=int, default=1, help='1: enable Event Semantic Label Graph regularization')
parser.add_argument('--eslg_lambda', type=float, default=0.05, help='Weight of ESLG semantic CE loss')
parser.add_argument('--eslg_alpha', type=float, default=0.10, help='Semantic target smoothing ratio')
parser.add_argument('--eslg_topk', type=int, default=6, help='Top-k semantic neighbours per event class')
parser.add_argument('--eslg_encoder', type=str, default='biobert', choices=['tfidf', 'biobert'], help='Text encoder for ESLG label graph')
parser.add_argument('--eslg_biobert_model', type=str, default='dmis-lab/biobert-base-cased-v1.1', help='BioBERT model name or local path')
parser.add_argument('--eslg_biobert_pooling', type=str, default='cls', choices=['cls', 'mean'], help='Pooling strategy for BioBERT event embeddings')
parser.add_argument('--eslg_biobert_device', type=str, default='cpu', help='Device used only for encoding event texts; cpu is safest')
parser.add_argument('--eslg_logit_gamma', type=float, default=0.0, help='Optional logit diffusion at validation/test; keep 0 for strict training-only ESLG')

if __name__ == '__main__':
    args = parser.parse_args()

    def run_model(l,dim,c):#params

        weight_decay = args.weight_decay
        lr = args.lr#args.b#params['lr']
        batch_size = args.batchsize#params['n_batch']
        n_epochs=args.n_epochs


        for index in range(1,6):
        #for index in range(5, 0, -1):
            ###### Dataset
            df_ddi_train = pd.read_csv('../data/Dengcross5datasets/Deng_S2/S2_DDIMDL_idx_train_cross_'+str(index)+'.csv',header=None)
            train_drug1 = torch.tensor(np.array(df_ddi_train.values[:, 0], dtype=int)).to(device=device)#1:1000
            train_drug2 = torch.tensor(np.array(df_ddi_train.values[:, 1], dtype=int)).to(device=device)
            train_label = torch.tensor(np.array(df_ddi_train.values[:, 2], dtype=int)).to(device=device)
            train_label = train_label - 1
            traindata = Data.TensorDataset(train_drug1, train_drug2, train_label)

            df_ddi_test = pd.read_csv('../data/Dengcross5datasets/Deng_S2/S2_DDIMDL_idx_test_similar_cross_'+str(index)+'.csv',header=None)
            test_drug1 = torch.tensor(np.array(df_ddi_test.values[:, 0], dtype=int)).to(device=device)
            test_drug2 = torch.tensor(np.array(df_ddi_test.values[:, 1], dtype=int)).to(device=device)
            test_label = torch.tensor(np.array(df_ddi_test.values[:, 2], dtype=int)).to(device=device)
            test_simdrug1 = torch.tensor(np.array(df_ddi_test.values[:, 3], dtype=int)).to(device=device)
            test_simdrug2 = torch.tensor(np.array(df_ddi_test.values[:, 4], dtype=int)).to(device=device)
            test_label = test_label - 1
            testdata = Data.TensorDataset(test_drug1, test_drug2, test_label,test_simdrug1,test_simdrug2)

            print(f"Training with {len(traindata)} samples, validating with {len(testdata)}")

            train_data_loader = Data.DataLoader(traindata, batch_size=batch_size, shuffle=True, drop_last=True)
            test_data_loader = Data.DataLoader(testdata, batch_size=batch_size, drop_last=False)

            model = model_S0(device,index,dim,l,c).to(device=device)

            # MSKT
            seen_ids = np.unique(np.concatenate([df_ddi_train.values[:,0], df_ddi_train.values[:,1]]).astype(int))
            model.set_seen_drugs(seen_ids.tolist(), topk=10)

            # Set training labels for adaptive mixup
            model.set_train_labels(train_label)

            # ---- LTF: Long-Tail Friendly Learning loss ----
            cfg = LTFConfig(
                loss_type=args.ltf_loss_type,
                cb_beta=args.ltf_cb_beta,
                focal_gamma=args.ltf_focal_gamma,
                focal_alpha_max=args.ltf_focal_alpha_max,
                la_tau=args.ltf_la_tau,
            )
            loss = build_ltf_loss(train_label, num_classes=65, device=device, cfg=cfg)

            eslg_regularizer = None
            if args.use_eslg:
                eslg_regularizer = build_event_label_graph_regularizer(
                    data_root='../data',
                    dataset='deng',
                    num_classes=65,
                    device=device,
                    topk=args.eslg_topk,
                    alpha=args.eslg_alpha,
                    encoder=args.eslg_encoder,
                    biobert_model=args.eslg_biobert_model,
                    biobert_pooling=args.eslg_biobert_pooling,
                    biobert_device=args.eslg_biobert_device,
                )
                print(f"[ESLG] enabled: dataset=deng, encoder={args.eslg_encoder}, num_classes=65, topk={args.eslg_topk}, alpha={args.eslg_alpha}, lambda={args.eslg_lambda}, logit_gamma={args.eslg_logit_gamma}")

            optimizer = optim.Adam(model.parameters(), lr=lr,weight_decay=weight_decay)#
            #scheduler = optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 0.96 ** (epoch))
            #scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
            print("train!",index,dim,l,c)

            train(model, train_data_loader, index,l,dim,c,test_data_loader, loss, optimizer, n_epochs, device,scheduler, eslg_regularizer=eslg_regularizer, eslg_lambda=args.eslg_lambda, eslg_logit_gamma=args.eslg_logit_gamma)
    # 设置超参数网格
    ls = [1, 2, 3, 4, 5]
    dims = [32, 64, 128, 256, 512]
    cs = [1, 2, 3, 4]

    # for l in ls:
    #     for dim in dims:
    #         # 根据 dim 限制 c 的范围
    #         if dim == 32:
    #             restricted_cs = [1, 2]
    #         elif dim == 64:
    #             restricted_cs = [1, 2, 3]
    #         else:
    #             restricted_cs = cs  # 如果没有限制，c 可以为 [1, 2, 3, 4]
    #
    #         for c in restricted_cs:
    #             run_model(l, dim, c)
    run_model(1, 128, 3)

