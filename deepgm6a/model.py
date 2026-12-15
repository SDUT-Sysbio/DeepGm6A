import random
import torch
from torch import nn
from . import utils


class AttentionPool(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, x, mask):
        if mask.dtype != torch.bool:
            mask = mask.bool()

        if mask.ndim != 2:
            raise ValueError(f"mask must be 2D, got {tuple(mask.shape)}")

        if x.ndim != 3:
            raise ValueError(f"x must be 3D, got {tuple(x.shape)}")

        if mask.shape != x.shape[:2]:
            raise ValueError(
                f"mask shape {tuple(mask.shape)} "
                f"does not match x {tuple(x.shape[:2])}"
            )

        if (~mask.any(dim=1)).any():
            raise ValueError("sample with no valid transcript")

        scores = self.attn(x).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        pooled = (x * weights.unsqueeze(-1)).sum(dim=1)

        return pooled, weights


class ResBlock1d(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2

        self.conv1 = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
            ),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )

        self.conv2 = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
            ),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )

    def forward(self, x):
        return x + self.conv2(self.conv1(x))


class DilatedStack(nn.Module):
    def __init__(self, channels, layers=4):
        super().__init__()

        self.net = nn.Sequential()

        for i in range(layers):
            self.net.add_module(
                f"block_{i}",
                ResBlock1d(
                    channels,
                    dilation=2 ** i,
                ),
            )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.net(x)
        x = x.permute(0, 2, 1)
        return x


class Permute(nn.Module):
    def __init__(self, *order):
        super().__init__()
        self.order = order

    def forward(self, x):
        return x.permute(self.order)


class Onehot(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):
        return nn.functional.one_hot(
            x.long(),
            num_classes=self.n,
        ).float()


class DeepGm6A(nn.Module):
    def __init__(self, mode="full", halfseqlen=400, oh=True):
        super().__init__()

        self.mode = mode
        self.halfseqlen = halfseqlen
        self.oh = Onehot(6) if oh else oh

        self.conv_model = nn.Sequential(
            Permute(0, 2, 1),
            nn.Conv1d(
                6,
                utils.conv_len,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(utils.conv_len),
            nn.GELU(),
            nn.Conv1d(
                utils.conv_len,
                utils.conv_len,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(utils.conv_len),
            nn.GELU(),
            Permute(0, 2, 1),
        )

        self.token_emb = nn.Sequential(
            nn.Linear(
                6,
                utils.latent
                - utils.conv_len
                - utils.emb_len,
            )
        )

        self.genometrans = nn.Sequential(
            nn.Linear(
                utils.emb_len,
                utils.emb_len,
            )
        )

        self.trans = DilatedStack(
            utils.latent,
            layers=4,
        )

        self.lstm = nn.GRU(
            utils.latent,
            utils.latent // 2,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.2,
        )

        self.tail = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(
                utils.latent + utils.fea_len,
                utils.latent // 4,
            ),
            Permute(0, 2, 1),
            nn.BatchNorm1d(utils.latent // 4),
            Permute(0, 2, 1),
            nn.GELU(),
            nn.Linear(
                utils.latent // 4,
                utils.latent // 8,
            ),
            Permute(0, 2, 1),
            nn.BatchNorm1d(utils.latent // 8),
            Permute(0, 2, 1),
            nn.GELU(),
            nn.Linear(
                utils.latent // 8,
                2,
            ),
        )

    def forward(self, x, emb, *args):
        if self.oh:
            x = self.oh(x)

        te = self.token_emb(x)
        me = self.conv_model(x)
        x = torch.cat([te, me], dim=-1)

        if self.mode == "seqonly":
            emb = emb.zero_()
        elif self.mode == "genomeonly":
            x = x.zero_()

        y = self.genometrans(emb)
        x = torch.cat([x, y], dim=-1)

        x = self.trans(x)
        x = self.lstm(x)[0]
        x = self.tail(x)

        return x[:, x.shape[1] // 2]


class DeepGm6A_Ensemble(nn.Module):
    def __init__(
        self,
        mode="full",
        halfseqlen=400,
        oh=True,
        base_model=None,
    ):
        super().__init__()

        self.model = (
            DeepGm6A(
                mode=mode,
                halfseqlen=halfseqlen,
                oh=oh,
            )
            if base_model is None
            else base_model
        )

        self.attn_pool = AttentionPool(2)

    def forward(
        self,
        x,
        emb,
        transcript_mask,
        *args,
    ):
        if x.ndim != 3:
            raise ValueError(
                f"x must be [B,T,L], got {tuple(x.shape)}"
            )

        if emb.ndim != 4:
            raise ValueError(
                f"emb must be [B,T,L,E], got {tuple(emb.shape)}"
            )

        if transcript_mask.ndim != 2:
            raise ValueError(
                f"mask must be [B,T], got {tuple(transcript_mask.shape)}"
            )

        if transcript_mask.dtype != torch.bool:
            transcript_mask = transcript_mask.bool()

        if transcript_mask.shape != x.shape[:2]:
            raise ValueError(
                f"mask shape {tuple(transcript_mask.shape)} "
                f"does not match x {tuple(x.shape[:2])}"
            )

        if emb.shape[:3] != x.shape:
            raise ValueError(
                f"emb shape {tuple(emb.shape[:3])} "
                f"does not match x {tuple(x.shape)}"
            )

        if (~transcript_mask.any(dim=1)).any():
            raise ValueError("sample with no valid transcript")


        if (~transcript_mask.any(dim=1)).any():
            raise ValueError("sample with no valid transcript")

        b, t, l = x.shape
        e = emb.shape[-1]

        x_flat = x.reshape(b * t, l)
        emb_flat = emb.reshape(b * t, l, e)
        mask_flat = transcript_mask.reshape(b * t)

        b, t, l = x.shape
        e = emb.shape[-1]

        x_flat = x.reshape(b * t, l)
        emb_flat = emb.reshape(b * t, l, e)
        mask_flat = transcript_mask.reshape(b * t)

        valid_x = x_flat[mask_flat]
        valid_emb = emb_flat[mask_flat]

        if valid_x.shape[0] == 0:
            raise ValueError("batch contains no valid transcript")

        valid_out = self.model(
            valid_x,
            valid_emb,
            *args,
        )

        if valid_out.ndim != 2:
            raise RuntimeError(
                f"DeepGm6A output must be 2D, got {tuple(valid_out.shape)}"
            )

        out_dim = valid_out.shape[-1]

        out_flat = torch.zeros(
            b * t,
            out_dim,
            dtype=valid_out.dtype,
            device=valid_out.device,
        )

        out_flat[mask_flat] = valid_out
        out = out_flat.view(b, t, out_dim)

        weighted_out, _ = self.attn_pool(
            out,
            transcript_mask,
        )

        return weighted_out[:, -1:]


class TriLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return nn.functional.binary_cross_entropy_with_logits(
            x,
            y[:, -1:],
        )


sw = 2


class DeepPromise(nn.Module):
    def __init__(self, mode="enac"):
        super().__init__()

        self.mode = mode
        self.oh = Onehot(6)
        self.uf = torch.nn.Unfold((sw, 5))
        self.emb = nn.Linear(5, 5)

        self.conv1 = nn.Sequential(
            self.gen_conv_block(5, 64),
            nn.Dropout(0.2),
            self.gen_conv_block(64, 64),
            nn.Dropout(0.2),
            self.gen_conv_block(64, 64),
            nn.Dropout(0.2),
            self.gen_conv_block(64, 64),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(3712, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def gen_conv_block(self, i, o):
        return nn.Sequential(
            nn.Conv1d(i, o, 5),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

    def forward(self, x, emb, *args):
        b, l = x.shape
        x = self.oh(x)[:, :, :-1]

        if self.mode == "enac":
            x = x.unsqueeze(1)
            x = self.uf(x).reshape(
                b,
                -1,
                5,
                l - sw + 1,
            )
            x = x.sum(dim=1) / sw

        elif self.mode == "embedding":
            x = self.emb(x).transpose(1, 2)

        elif self.mode == "onehot":
            x = x.transpose(1, 2)

        else:
            raise Exception("wrong mode")

        x = self.conv1(x)
        x = self.head(x)[:, 0]

        return x


class DeepPromiseEnsemble(nn.Module):
    def __init__(self, *models):
        super().__init__()

        self.models = models
        self.w = nn.Parameter(
            torch.tensor([0.3, 0.3, 0.3])
        )

    def forward(self, *x):
        device = self.w.device

        x = torch.cat(
            [
                model(*x)
                .unsqueeze(-1)
                .detach()
                .to(device)
                for model in self.models
            ],
            dim=-1,
        ).to(device)

        return (self.w * x).sum(dim=-1)


class DPLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = nn.BCEWithLogitsLoss()

    def forward(self, x, y):
        return self.loss(
            x,
            y[:, -1],
        )


class BasicCNN(nn.Module):
    def __init__(self, halfseqlen=400, oh=True):
        super().__init__()

        self.halfseqlen = halfseqlen
        self.oh = Onehot(6) if oh else oh

        self.net = nn.Sequential(
            Permute(0, 2, 1),
            nn.Conv1d(
                6,
                64,
                kernel_size=7,
                padding=3,
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(
                64,
                128,
                kernel_size=5,
                padding=2,
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
            Permute(0, 2, 1),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x, emb, *args):
        if self.oh:
            x = self.oh(x)

        features = self.net(x)
        return self.classifier(
            features[:, 0, :]
        )
