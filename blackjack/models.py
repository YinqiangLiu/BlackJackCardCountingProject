"""Small CPU models, with model-selection data separate from calibration."""
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from xgboost import XGBClassifier
from .evaluation import valid_mask


def prefix_rows(x, lengths, labels, stride=5):
    mask=valid_mask(lengths,x.shape[1])
    mask &= (np.arange(x.shape[1])[None,:]-19)%stride==0
    counts=np.maximum(1,mask.sum(1))
    weights=np.broadcast_to((1/counts)[:,None],mask.shape)[mask]
    weights*=len(weights)/weights.sum()
    return x[mask],np.broadcast_to(labels[:,None],mask.shape)[mask],weights


def fit_xgb(x, data, masks, seed, directory, tag='xgboost'):
    train,tune=masks['train'],masks['tune']
    xt,yt,wt=prefix_rows(x[train],data['lengths'][train],data['labels'][train])
    xv,yv,wv=prefix_rows(x[tune],data['lengths'][tune],data['labels'][tune])
    model=XGBClassifier(n_estimators=250,max_depth=3,learning_rate=.06,
                        min_child_weight=10,subsample=.8,colsample_bytree=.8,
                        reg_lambda=5,tree_method='hist',n_jobs=4,
                        eval_metric='logloss',early_stopping_rounds=20,random_state=seed)
    model.fit(xt,yt,sample_weight=wt,eval_set=[(xv,yv)],sample_weight_eval_set=[wv],verbose=False)
    Path(directory).mkdir(parents=True,exist_ok=True)
    model.save_model(Path(directory)/f'{tag}_{seed}.ubj')
    return model,dict(best_iteration=int(model.best_iteration),train_prefixes=len(yt),tune_prefixes=len(yv))


def predict_xgb(model,x):
    out=np.empty(x.shape[:2],dtype=np.float32)
    for i in range(0,len(x),256):
        b=x[i:i+256]
        out[i:i+256]=model.predict_proba(b.reshape(-1,b.shape[-1]))[:,1].reshape(b.shape[:2])
    return out


class PrefixGRU(nn.Module):
    def __init__(self,n_features,hidden=32):
        super().__init__()
        self.gru=nn.GRU(n_features,hidden,batch_first=True)
        self.head=nn.Linear(hidden,1)

    def forward(self,x):
        h,_=self.gru(x)
        return self.head(h).squeeze(-1)


def setup_torch(seed):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)


def fit_gru(x,data,masks,seed,directory,max_epochs=12):
    setup_torch(seed)
    train,tune=masks['train'],masks['tune']
    # Summaries fitted exclusively to training prefixes, without padded tails.
    valid=valid_mask(data['lengths'][train],x.shape[1],minimum=1)
    observed=x[train][valid]
    mean=observed.mean(0); std=np.maximum(observed.std(0),.05)
    z=np.clip((x-mean)/std,-15,15).astype(np.float32)
    tensor=torch.from_numpy(z)
    labels=torch.from_numpy(data['labels'].astype(np.float32))
    valid=torch.from_numpy(valid_mask(data['lengths'],x.shape[1]).astype(np.float32))
    model=PrefixGRU(x.shape[-1])
    optimizer=torch.optim.Adam(model.parameters(),lr=.002,weight_decay=1e-4)
    criterion=nn.BCEWithLogitsLoss(reduction='none')
    train_idx=np.flatnonzero(train); tune_idx=np.flatnonzero(tune)
    rng=np.random.default_rng(seed)
    history=[]; best_loss=np.inf; bad=0; best=None
    for epoch in range(max_epochs):
        model.train(); losses=[]
        for ids in np.array_split(rng.permutation(train_idx),max(1,int(np.ceil(len(train_idx)/128)))):
            optimizer.zero_grad()
            logits=model(tensor[ids])
            mask=valid[ids]
            per=criterion(logits,labels[ids,None].expand_as(logits))*mask
            loss=(per.sum(1)/mask.sum(1).clamp_min(1)).mean()
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();losses.append(loss.item())
        model.eval(); val=[]
        with torch.no_grad():
            for ids in np.array_split(tune_idx,max(1,int(np.ceil(len(tune_idx)/256)))):
                logits=model(tensor[ids]);mask=valid[ids]
                per=criterion(logits,labels[ids,None].expand_as(logits))*mask
                val.extend((per.sum(1)/mask.sum(1).clamp_min(1)).tolist())
        v=float(np.mean(val));history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),tune_loss=v))
        print(f'  GRU seed {seed}, epoch {epoch+1}: train={np.mean(losses):.4f}, tune={v:.4f}',flush=True)
        if v<best_loss-1e-4:
            best_loss=v;best=copy.deepcopy(model.state_dict());bad=0
        else:
            bad+=1
        if bad>=3:
            break
    model.load_state_dict(best)
    model.eval()
    Path(directory).mkdir(parents=True,exist_ok=True)
    torch.save(dict(state_dict=best,n_features=x.shape[-1],mean=mean,std=std),Path(directory)/f'gru_{seed}.pt')
    return (model,mean,std),history


def predict_gru(bundle,x):
    model,mean,std=bundle
    out=np.empty(x.shape[:2],dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0,len(x),256):
            z=np.clip((x[i:i+256]-mean)/std,-15,15).astype(np.float32)
            out[i:i+256]=torch.sigmoid(model(torch.from_numpy(z))).numpy()
    return out


def load_models(directory,seed=0):
    setup_torch(seed)
    xgb=XGBClassifier(n_jobs=4)
    xgb.load_model(Path(directory)/f'xgboost_{seed}.ubj')
    saved=torch.load(Path(directory)/f'gru_{seed}.pt',map_location='cpu',weights_only=False)
    gru=PrefixGRU(saved['n_features']);gru.load_state_dict(saved['state_dict']);gru.eval()
    return xgb,(gru,saved['mean'],saved['std'])
