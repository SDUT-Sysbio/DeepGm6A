from sklearn.metrics import roc_curve, precision_recall_curve, auc, accuracy_score, recall_score, precision_score, f1_score, matthews_corrcoef, classification_report
import torch
from torch import nn
from tqdm import tqdm
from . import utils
import os

def train_loop(dataloader, model, device, loss_fn, optimizer, scheduler, epoch, accumulation_steps=1):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.train()
    optimizer.zero_grad()

    total_loss = 0.0

    for batch, (X, y) in enumerate(dataloader):
        X = [x.to(device) for x in X]
        y = y.to(device)
        pred = model(*X)
        loss = loss_fn(pred, y)

        total_loss += loss.item()

        loss = loss / accumulation_steps
        loss.backward()

        if (batch + 1) % accumulation_steps == 0 or (batch + 1) == num_batches:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step(epoch + batch / num_batches)

        if batch % 1000 == 0:
            current = batch * len(X[0])

            avg_loss = total_loss / (batch + 1)

            print(f"   [Train] Epoch {epoch+1} | Avg Loss: {avg_loss:>7.4f} | [{current:>6d}/{size:>6d}]")



def test_loop(
    dataloader,
    model,
    device,
    loss_fn,
    prefix="Test",
):
    num_batches = len(dataloader)

    if num_batches == 0:
        raise ValueError(
            f"{prefix}: dataloader is empty"
        )

    test_loss = 0.0
    preds = []
    ys = []

    model.eval()

    with torch.no_grad():
        for X, y in dataloader:
            X = [
                x.to(device)
                for x in X
            ]

            y = y.to(device)

            pred = model(*X)

            test_loss += (
                loss_fn(
                    pred,
                    y,
                ).item()
            )

            preds.extend(
                torch.sigmoid(
                    pred[:, -1]
                )
                .detach()
                .cpu()
                .tolist()
            )

            ys.extend(
                y[:, -1]
                .detach()
                .cpu()
                .tolist()
            )

    test_loss /= num_batches

    if len(preds) != len(ys):
        raise RuntimeError(
            f"{prefix}: "
            f"prediction/label length mismatch: "
            f"{len(preds)} vs {len(ys)}"
        )

    if len(ys) == 0:
        raise ValueError(
            f"{prefix}: no evaluation samples"
        )


    unique_labels = set(
        float(v)
        for v in ys
    )

    if not unique_labels.issubset(
        {0.0, 1.0}
    ):
        raise ValueError(
            f"{prefix}: "
            f"unexpected labels: "
            f"{sorted(unique_labels)}"
        )

    if len(unique_labels) < 2:
        raise ValueError(
            f"{prefix}: "
            "AUROC/AUPRC require both "
            "positive and negative samples"
        )

    n_total = len(ys)

    n_pos = sum(
        int(v == 1)
        for v in ys
    )

    n_neg = (
        n_total
        - n_pos
    )

    prevalence = (
        n_pos
        / n_total
    )

    random_auroc = 0.5
    random_auprc = prevalence

    binary_preds = [
        p > 0.5
        for p in preds
    ]

    fpr, tpr, throc = roc_curve(
        ys,
        preds,
    )

    aucc = auc(
        fpr,
        tpr,
    )

    prec, reca, thprc = (
        precision_recall_curve(
            ys,
            preds,
        )
    )

    auprcc = auc(
        reca,
        prec,
    )

    mcc = matthews_corrcoef(
        ys,
        binary_preds,
    )

    report = classification_report(
        ys,
        binary_preds,
        output_dict=True,
        zero_division=0,
    )

    acc = report[
        "accuracy"
    ]

    report[
        "_evaluation"
    ] = {
        "n_total": n_total,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "prevalence": prevalence,
        "random_auroc": random_auroc,
        "random_auprc": random_auprc,
        "threshold": 0.5,
    }

    print(
        f"[{prefix}] "
        f"Loss: {test_loss:.4f} | "
        f"ACC: {acc * 100:.2f}% | "
        f"AUROC: {aucc:.4f} | "
        f"AUPRC: {auprcc:.4f} | "
        f"MCC: {mcc:.4f}"
    )

    print(
        f"[{prefix}] "
        f"N={n_total:,} | "
        f"Pos={n_pos:,} | "
        f"Neg={n_neg:,} | "
        f"Prevalence={prevalence:.4f} | "
        f"Random AUROC={random_auroc:.4f} | "
        f"Random AUPRC={random_auprc:.4f}"
    )

    return (
        test_loss,
        aucc,
        auprcc,
        fpr,
        tpr,
        throc,
        prec,
        reca,
        thprc,
        mcc,
        report,
    )


def train(
    model,
    loss_fn,
    optimizer,
    scheduler,
    train_dl,
    val_dl,
    epochs=15,
    device="cpu",
    accumulation_steps=1,
    save_path="best_model.pt",
):
    best_auprc = 0.0

    print("=" * 80)
    print(
        f"{'Epoch':^10} | "
        f"{'State':^10} | "
        f"{'Metrics'}"
    )
    print("=" * 80)

    for t in range(epochs):
        train_loop(
            train_dl,
            model,
            device,
            loss_fn,
            optimizer,
            scheduler,
            t,
            accumulation_steps,
        )

        results = test_loop(
            val_dl,
            model,
            device,
            loss_fn,
            prefix="Val",
        )

        current_auprc = (
            results[2]
        )

        if (
            current_auprc
            > best_auprc
        ):
            best_auprc = (
                current_auprc
            )

            save_dir = (
                os.path.dirname(
                    save_path
                )
            )

            if (
                save_dir
                and not os.path.exists(
                    save_dir
                )
            ):
                os.makedirs(
                    save_dir
                )

            torch.save(
                model,
                save_path,
            )

            print(
                "   > New Best Model "
                f"- Saved to: {save_path} "
                f"(AUPRC: "
                f"{best_auprc:.4f})"
            )

        else:
            print(
                "   > "
                f"(Best AUPRC: "
                f"{best_auprc:.4f})"
            )

        print(
            "-" * 80
        )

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
