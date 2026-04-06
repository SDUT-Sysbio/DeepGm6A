from sklearn.metrics import roc_curve, precision_recall_curve, auc, accuracy_score, recall_score, precision_score, f1_score, matthews_corrcoef, classification_report
import torch
from torch import nn
# 去掉了 GradScaler 和 autocast，防止 NaN
from tqdm import tqdm
from . import utils
import os

# --- 训练逻辑 ---
def train_loop(dataloader, model, device, loss_fn, optimizer, scheduler, epoch, accumulation_steps=1):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.train()
    optimizer.zero_grad()
    
    # [新增] 用于记录这一轮的总 Loss
    total_loss = 0.0 
    
    for batch, (X, y) in enumerate(dataloader):
        X = [x.to(device) for x in X]
        y = y.to(device)
        pred = model(*X)
        loss = loss_fn(pred, y)
        
        # [新增] 累加 Loss (注意先不除以 accumulation_steps，为了统计方便)
        total_loss += loss.item()
        
        loss = loss / accumulation_steps
        loss.backward()

        if (batch + 1) % accumulation_steps == 0 or (batch + 1) == num_batches:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step(epoch + batch / num_batches)

        # 减少打印频率，每 1000 个 batch 打一次
        if batch % 1000 == 0:
            current = batch * len(X[0])
            
            # [修改] 计算当前的平均 Loss
            # (batch + 1) 是目前已经跑过的 batch 数量
            avg_loss = total_loss / (batch + 1)
            
            print(f"   [Train] Epoch {epoch+1} | Avg Loss: {avg_loss:>7.4f} | [{current:>6d}/{size:>6d}]")
# def train_loop(dataloader, model, device, loss_fn, optimizer, scheduler, epoch, accumulation_steps=1):
#     size = len(dataloader.dataset)
#     num_batches = len(dataloader)
#     model.train()
#     optimizer.zero_grad()
    
#     for batch, (X, y) in enumerate(dataloader):
#         X = [x.to(device) for x in X]
#         y = y.to(device)
#         pred = model(*X)
#         loss = loss_fn(pred, y)
#         loss = loss / accumulation_steps
#         loss.backward()

#         if (batch + 1) % accumulation_steps == 0 or (batch + 1) == num_batches:
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#             optimizer.zero_grad()
#             if scheduler is not None:
#                 scheduler.step(epoch + batch / num_batches)

#         # 减少打印频率，每 1000 个 batch 打一次，避免刷屏
#         if batch % 1000 == 0:
#             loss_val = loss.item() * accumulation_steps
#             current = batch * len(X[0])
#             print(f"   [Train] Epoch {epoch+1} | Loss: {loss_val:>7.4f} | [{current:>6d}/{size:>6d}]")

# --- 测试/验证逻辑 (核心修改) ---
def test_loop(dataloader, model, device, loss_fn, prefix="Test"):
    num_batches = len(dataloader)
    test_loss = 0
    preds = []
    ys = []
    
    with torch.no_grad():
        for X, y in dataloader:
            X = [x.to(device) for x in X]
            y = y.to(device)
            model.eval()
            pred = model(*X)
            test_loss += loss_fn(pred, y).item()
            preds += (torch.sigmoid(pred[:, -1]).tolist())
            ys += (y[:, -1].tolist())

    test_loss /= num_batches
    
    try:
        # 计算各种指标
        fpr, tpr, throc = roc_curve(ys, preds)
        aucc = auc(fpr, tpr)
        prec, reca, thprc = precision_recall_curve(ys, preds)
        auprcc = auc(reca, prec)
        mcc = matthews_corrcoef(ys, torch.tensor(preds) > 0.5)
        report = classification_report(ys, torch.tensor(preds) > 0.5, output_dict=True)
        acc = report['accuracy']
        
        # [修改点] 格式化打印，区分 Val 和 Test，并补全指标
        print(f"[{prefix}] Loss: {test_loss:.4f} | ACC: {acc*100:.2f}% | AUROC: {aucc:.4f} | AUPRC: {auprcc:.4f} | MCC: {mcc:.4f}")
        
        return test_loss, aucc, auprcc, fpr, tpr, throc, prec, reca, thprc, mcc, report
    except Exception as e:
        print(f"[{prefix}] Error calculating metrics: {e}")
        return test_loss, 0, 0, [], [], [], [], [], [], 0, {}

# --- 主训练函数 ---
# def train(model, loss_fn, optimizer, scheduler, train_dl, test_dl, epochs=15, device='cpu', accumulation_steps=1, save_path="best_model.pt"):
#     best_acc = 0.0
    
#     print("="*80)
#     print(f"{'Epoch':^10} | {'State':^10} | {'Metrics'}")
#     print("="*80)
    
#     for t in range(epochs):
#         # 1. 训练
#         train_loop(train_dl, model, device, loss_fn, optimizer, scheduler, t, accumulation_steps)
        
#         # 2. 验证 (传入 prefix='Val')
#         results = test_loop(test_dl, model, device, loss_fn, prefix=" Val ")
#         report = results[-1]
        
#         if isinstance(report, dict) and 'accuracy' in report:
#             current_acc = report['accuracy']
            
#             # 保存逻辑
#             if current_acc > best_acc:
#                 diff = current_acc - best_acc
#                 best_acc = current_acc
                
#                 # 自动创建目录
#                 save_dir = os.path.dirname(save_path)
#                 if save_dir and not os.path.exists(save_dir):
#                     os.makedirs(save_dir)
                    
#                 torch.save(model, save_path)
#                 print(f"   > New Best Model- Saved to: {save_path}")
#             else:
#                 print(f"   > (Best Acc: {best_acc:.4f})")
        
#         print("-" * 80)

def train(model, loss_fn, optimizer, scheduler, train_dl, test_dl, epochs=15, device='cpu', accumulation_steps=1, save_path="best_model.pt"):
    # [修改点 1] 初始化最佳指标为 AUPRC，而不是 Accuracy
    best_auprc = 0.0
    
    print("="*80)
    print(f"{'Epoch':^10} | {'State':^10} | {'Metrics'}")
    print("="*80)
    
    for t in range(epochs):
        # 1. 训练
        train_loop(train_dl, model, device, loss_fn, optimizer, scheduler, t, accumulation_steps)
        
        # 2. 验证 (传入 prefix='Val')
        # test_loop 返回值的顺序是: test_loss, aucc, auprcc, fpr, tpr, throc, prec, reca, thprc, mcc, report
        results = test_loop(test_dl, model, device, loss_fn, prefix=" Val ")
        
        # [修改点 2] 获取 AUPRC (它在返回元组的第3个位置，索引是2)
        current_auprc = results[2]
        
        # [修改点 3] 判断逻辑改为：如果当前 AUPRC 更高，则保存模型
        if current_auprc > best_auprc:
            diff = current_auprc - best_auprc
            best_auprc = current_auprc
            
            # 自动创建目录
            save_dir = os.path.dirname(save_path)
            if save_dir and not os.path.exists(save_dir):
                os.makedirs(save_dir)
                
            torch.save(model, save_path)
            # [修改点 4] 打印信息更新为显示 AUPRC
            print(f"   > New Best Model - Saved to: {save_path} (AUPRC: {best_auprc:.4f})")
        else:
            print(f"   > (Best AUPRC: {best_auprc:.4f})")
        
        print("-" * 80)

def pred_loop(dataloader, model, device='cpu'):
    num_batches = len(dataloader)
    preds = []
    ys = []
    with torch.no_grad():
        for X, y in tqdm(dataloader, total=num_batches):
            X = [x.to(device) for x in X]
            y = y.to(device)
            model.eval()
            pred = model(*X)
            preds += (torch.sigmoid(pred[:, -1]).tolist())
            ys += (y[:, -1].tolist())
    return preds, ys

def nano_test_loop(dataloader, model, device, loss_fn):
    # size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct, size = 0, 0, 0

    preds = []
    ys = []
    with torch.no_grad():
        for X, y in dataloader:
            X = [x.to(device) for x in X]
            y = y.to(device)

            model.eval()
            pred = model(*X)
            test_loss += loss_fn(pred, y).item()
            # status = ((pred > 0.5) == y).type(torch.float)
            # correct += status.sum().item()
            # size += len(status)

            preds += (pred[0].tolist())
            ys += (y.tolist())

    test_loss /= num_batches
    # correct /= size
    fpr, tpr, throc = roc_curve(ys, preds)
    aucc = auc(fpr, tpr)
    prec, recall, thprc = precision_recall_curve(ys, preds)
    auprcc = auc(recall, prec)
    acc = accuracy_score(ys, torch.tensor(preds) > 0.5)
    rs = recall_score(ys, torch.tensor(preds) > 0.5)
    ps = precision_score(ys, torch.tensor(preds) > 0.5)
    print(f"[Test] ACC: {(100*acc):>0.1f}%, Loss: {test_loss:>8f}, AUROC: {aucc:>.4f}, AUPRC: {auprcc:>.4f}, Recall: {rs:>.4f}, Precision: {ps:>.4f}, Size: {len(ys)}")
    return correct, test_loss, aucc, auprcc, fpr, tpr, throc, prec, recall, thprc, preds, ys

def nano_pred_loop(dataloader, model, device='cpu'):
    preds = []
    ys = []
    with torch.no_grad():
        for X, y in tqdm(dataloader):
            X = [x.to(device) for x in X]
            y = y.to(device)
            model.eval()
            pred = model(*X)
            preds += (pred[0].tolist())
            ys += y.tolist()
    return preds, ys


def dp_test_loop(dataloader, model, device, loss_fn,prefix="Test"):
    # size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss = 0

    preds = []
    ys = []
    
    with torch.no_grad():
        for X, y in tqdm(dataloader, desc=prefix, mininterval=10.0, maxinterval=30.0):
            X = [x.to(device) for x in X]
            y = y.to(device)

            model.eval()
            pred = model(*X)
            test_loss += loss_fn(pred, y).item()
            
            preds += (torch.sigmoid(pred).tolist())
            ys += (y[:, -1].tolist())

    test_loss /= num_batches
    fpr, tpr, throc = roc_curve(ys, preds)
    aucc = auc(fpr, tpr)
    prec, reca, thprc = precision_recall_curve(ys, preds)
    auprcc = auc(reca, prec)
    mcc = matthews_corrcoef(ys, torch.tensor(preds) > 0.5)
    report = classification_report(ys, torch.tensor(preds) > 0.5, output_dict=True)
    
    print(f"[Test] ACC: {(100*report['accuracy']):>0.1f}%, Loss: {test_loss:>8f}, AUROC: {aucc:>.4f}, AUPRC: {auprcc:>.4f}, Size: {len(ys)}, Ratio: {(sum(ys)/len(ys)):.5f}")
    return test_loss, aucc, auprcc, fpr, tpr, throc, prec, reca, thprc, mcc, report
