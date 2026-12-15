import pandas as pd
import numpy as np
from tqdm import tqdm
import pickle
import joblib
import os

from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

import torch
from torch import nn

from . import utils






class MultiDS(Dataset):
    """
    一个 grp = 一个预测位点。

    每个位点可以对应多个 transcript。
    Dataset 会将 transcript 数补齐到 utils.max_t，并额外返回
    transcript_mask：

        True  = 真实 transcript
        False = padding transcript

    返回：
        (
            sample_pad,       [max_t, L]
            emb_pad,          [max_t, L, 12]
            transcript_mask,  [max_t]
        ),
        target               [1]
    """

    def __init__(self, data):
        self.data = data.reset_index(drop=True)

        self.x1 = self.data["x1"].values
        self.x2 = self.data["x2"].values
        self.label = self.data["label"].values

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        raw_x1 = self.x1[idx]
        raw_x2 = self.x2[idx]
        raw_label = self.label[idx]

        target_len = 2 * utils.half_length + 1
        emb_dim = 12




        if isinstance(
            raw_label,
            (list, tuple, np.ndarray, pd.Series),
        ):
            labels = np.asarray(
                raw_label,
                dtype=np.float32,
            ).reshape(-1)

            unique_labels = np.unique(labels)

            if len(unique_labels) != 1:
                raise ValueError(
                    "MultiDS 检测到同一 grp 内标签冲突："
                    f"{unique_labels.tolist()}"
                )

            lbl = float(unique_labels[0])

        else:
            lbl = float(raw_label)

        if lbl not in (0.0, 1.0):
            raise ValueError(
                f"MultiDS 检测到非法标签：{lbl}"
            )




        if len(raw_x1) != len(raw_x2):
            raise ValueError(
                "MultiDS 中 sequence 与 embedding "
                "的 transcript 数量不一致："
                f"{len(raw_x1)} vs {len(raw_x2)}"
            )

        if len(raw_x1) == 0:
            raise ValueError(
                "MultiDS 检测到没有有效 transcript 的样本"
            )

        if len(raw_x1) > utils.max_t:
            raise ValueError(
                f"grp contains {len(raw_x1)} transcripts, "
                f"exceeding max_t={utils.max_t}"
            )

        actual_n = len(raw_x1)

        fixed_x1 = []
        fixed_x2 = []




        for i in range(actual_n):




            seq = list(raw_x1[i])

            if len(seq) > target_len:
                mid = len(seq) // 2
                start = mid - utils.half_length

                seq = seq[
                    start:
                    start + target_len
                ]

            elif len(seq) < target_len:
                seq = (
                    seq
                    + [5] * (
                        target_len - len(seq)
                    )
                )

            if len(seq) != target_len:
                raise ValueError(
                    "sequence 长度修正失败："
                    f"{len(seq)} != {target_len}"
                )

            fixed_x1.append(seq)




            emb = np.asarray(
                raw_x2[i],
                dtype=np.float32,
            )

            if emb.ndim != 2:
                raise ValueError(
                    "embedding 必须是二维矩阵，"
                    f"当前 ndim={emb.ndim}"
                )

            if emb.shape[1] != emb_dim:
                raise ValueError(
                    "embedding feature 数量错误："
                    f"{emb.shape[1]} != {emb_dim}"
                )

            if emb.shape[0] > target_len:
                mid = emb.shape[0] // 2
                start = mid - utils.half_length

                emb = emb[
                    start:
                    start + target_len,
                    :
                ]

            elif emb.shape[0] < target_len:

                pad_rows = (
                    target_len
                    - emb.shape[0]
                )

                pad_mat = np.full(
                    (
                        pad_rows,
                        emb_dim,
                    ),
                    -1.0,
                    dtype=np.float32,
                )

                emb = np.vstack(
                    [
                        emb,
                        pad_mat,
                    ]
                )

            if emb.shape != (
                target_len,
                emb_dim,
            ):
                raise ValueError(
                    "embedding shape 修正失败："
                    f"{emb.shape} != "
                    f"({target_len}, {emb_dim})"
                )

            fixed_x2.append(emb)




        current_sample = torch.tensor(
            np.asarray(
                fixed_x1,
                dtype=np.int64,
            ),
            dtype=torch.long,
        )

        current_emb = torch.tensor(
            np.stack(
                fixed_x2,
                axis=0,
            ),
            dtype=torch.float,
        )




        sample_pad = torch.full(
            (
                utils.max_t,
                target_len,
            ),
            5,
            dtype=torch.long,
        )

        emb_pad = torch.full(
            (
                utils.max_t,
                target_len,
                emb_dim,
            ),
            -1.0,
            dtype=torch.float,
        )

        sample_pad[
            :actual_n,
            :
        ] = current_sample

        emb_pad[
            :actual_n,
            :,
            :
        ] = current_emb







        transcript_mask = torch.zeros(
            utils.max_t,
            dtype=torch.bool,
        )

        transcript_mask[
            :actual_n
        ] = True

        current_target = torch.tensor(
            [lbl],
            dtype=torch.float,
        )

        return (
            sample_pad,
            emb_pad,
            transcript_mask,
        ), current_target






def dffea_multi(
    df,
    pos_label="m6a_pos",
    neg_label="m6a_neg",
    mode="full",
):
    results = []

    for enst, i in tqdm(
        df.iterrows(),
        total=df.shape[0],
    ):
        results.append(
            task_multi(
                i.to_dict(),
                i.pos,
                pos_label,
                neg_label,
                mode,
            )
        )

    if len(results) == 0:
        return [], []

    return list(
        zip(*results)
    )


def task_multi(
    i,
    k,
    pos_label,
    neg_label,
    mode="full",
):
    x1 = genseq(
        i["seq"],
        k,
        utils.half_length,
    )

    if mode == "seqonly":

        x2 = np.zeros(
            (
                2 * utils.half_length + 1,
                12,
            ),
            dtype=np.float32,
        )

    else:

        x2 = genemb(
            i["seq"],
            k,
            utils.half_length,
            i,
            pos_label,
        )

        x2 = np.asarray(
            x2,
            dtype=np.float32,
        )

    return x1, x2


def df2ds_multi(
    traindf,
    agg=True,
    return_grp=False,
    mode="full",
):
    """
    将展开后的 transcript dataframe 转为 Dataset。

    agg=True 时：
        一个 grp 聚合成一个位点样本。

    重要：
        在聚合之前检查每个 grp 是否只有一个标签。
    """

    if not isinstance(
        traindf,
        pd.DataFrame,
    ):
        raise TypeError(
            "df2ds_multi 输入必须是 pandas DataFrame"
        )

    if traindf.empty:
        raise ValueError(
            "df2ds_multi 输入为空"
        )

    required = {
        "seq",
        "pos",
        "grp",
        "label",
    }

    missing = (
        required
        - set(traindf.columns)
    )

    if missing:
        raise ValueError(
            "df2ds_multi 缺少字段："
            f"{missing}"
        )


    traindf = traindf.copy()




    if agg:

        conflict = (
            traindf
            .groupby(
                "grp",
                sort=False,
            )["label"]
            .nunique()
            .gt(1)
        )

        n_conflict = int(
            conflict.sum()
        )

        if n_conflict != 0:
            raise ValueError(
                "df2ds_multi 输入中仍存在 "
                f"{n_conflict} 个标签冲突 grp"
            )




    x1, x2 = dffea_multi(
        traindf,
        mode=mode,
    )

    if len(x1) != len(traindf):
        raise RuntimeError(
            "生成的 sequence feature 数量"
            "与 dataframe 行数不一致"
        )

    if len(x2) != len(traindf):
        raise RuntimeError(
            "生成的 embedding feature 数量"
            "与 dataframe 行数不一致"
        )

    traindf["x1"] = x1
    traindf["x2"] = x2




    if agg:

        traindf = (
            traindf[
                [
                    "x1",
                    "x2",
                    "grp",
                    "label",
                ]
            ]
            .groupby(
                "grp",
                sort=False,
            )
            .agg(list)
        )

        if return_grp:

            return (
                MultiDS(traindf),
                traindf.index.copy(),
            )

        return MultiDS(
            traindf
        )




    return DS(
        traindf[
            [
                "x1",
                "x2",
                "label",
            ]
        ]
        .to_numpy()
        .tolist()
    )






class DS(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        current_sample = torch.tensor(
            self.data[idx][0],
            dtype=torch.long,
        )

        current_emb = torch.tensor(
            self.data[idx][1],
            dtype=torch.float,
        )

        current_target = torch.tensor(
            self.data[idx][-1],
            dtype=torch.float,
        )

        return (
            current_sample,
            current_emb,
        ), current_target






def df2ds(
    df,
    downsample=False,
    neg_ratio=1,
    pos_label="m6a_pos",
    neg_label="m6a_neg",
):
    tasklist = []

    for enst, i in tqdm(
        df.iterrows(),
        total=df.shape[0],
    ):

        if utils.isnotna(
            i[pos_label]
        ):

            if (
                utils.isna(
                    i[neg_label]
                )
                or len(
                    i[neg_label]
                ) == 0
            ):
                i[neg_label] = set()
                ratio = 0

            else:

                ratio = (
                    len(
                        i[pos_label]
                    )
                    / len(
                        i[neg_label]
                    )
                    * neg_ratio
                )

            for k in sorted(
                i[pos_label]
                | i[neg_label]
            ):

                if (
                    downsample
                    and k
                    in i[neg_label]
                    and np.random.random()
                    > ratio
                ):
                    continue

                tasklist += [
                    delayed(task)(
                        i.to_dict(),
                        k,
                        pos_label,
                        neg_label,
                    )
                ]

    with utils.tqdm_joblib(
        tqdm(
            total=len(tasklist)
        )
    ) as pbar:

        x = Parallel(
            n_jobs=10
        )(
            tasklist
        )

    return DS(
        x
    )


def task(
    i,
    k,
    pos_label,
    neg_label,
):
    return (
        genseq(
            i["seq"],
            k,
            utils.half_length,
        ),
        genemb(
            i["seq"],
            k,
            utils.half_length,
            i,
            pos_label,
        ),
        genm6a(
            i["seq"],
            k,
            utils.half_length,
            i,
            pos_label,
            neg_label,
        )[
            utils.half_length
        ],
    )


def ds2dl(
    ds,
    drop_last=False,
    num_workers=0,
    shuffle=True,
    batch_size=256,
):
    return DataLoader(
        ds,
        shuffle=shuffle,
        batch_size=batch_size,
        drop_last=drop_last,
        num_workers=num_workers,
    )






def backseq(s):
    d = dict(
        zip(
            range(6),
            "AUCGNN",
        )
    )

    rs = ""

    for i in s.tolist():
        rs += d[i]

    return rs


def read_data(
    filename="all.pk",
):
    with open(
        filename,
        "rb",
    ) as f:
        pretrainds = pickle.load(
            f
        )

    return pretrainds


def splitdf(
    df,
    test_size=0.2,
    label="y",
):
    p_train, p_test = (
        train_test_split(
            df,
            test_size=test_size,
            random_state=42,
            stratify=df[label],
        )
    )

    return (
        p_train,
        p_test,
    )


def ssum(
    l,
    s=0,
):
    for i in tqdm(l):
        s += i

    return s


def gencl(
    k,
    i,
):
    r1 = None
    r2 = None

    for ds in i.index:

        if (
            isinstance(
                ds,
                int,
            )
            or "_"
            not in ds
            or ds
            in [
                "m6a_pos",
                "m6a_neg",
            ]
        ):
            continue

        j = ds.split("_")

        if r1 is None:

            r1 = np.zeros(
                int(
                    j[2]
                    .split("/")[1]
                )
            )

            r2 = np.zeros(
                int(
                    j[3]
                    .split("/")[1]
                )
            )

        if (
            isinstance(
                i[ds],
                set,
            )
            and k
            in i[ds]
        ):

            r1[
                int(
                    j[2]
                    .split("/")[0]
                )
            ] = 1

            r2[
                int(
                    j[3]
                    .split("/")[0]
                )
            ] = 1

    if sum(r1) == 0:
        r1[:] = 1
        r2[:] = 1

    return np.concatenate(
        [
            r1,
            r2,
        ]
    )






def genseq(
    seq,
    k,
    w,
):
    s = ""

    if k - w < 0:
        s += (
            "Z"
            * (
                w - k
            )
        )

    s += seq[
        max(
            k - w,
            0,
        ):
        k + w + 1
    ]

    if (
        k + w + 1
        > len(seq)
    ):
        s += (
            "Z"
            * (
                k
                + w
                + 1
                - len(seq)
            )
        )

    base = "ATCGNZ"

    dic = dict(
        zip(
            base,
            range(
                len(base)
            ),
        )
    )

    sl = [
        dic[i]
        if i in base
        else dic["N"]
        for i in s
    ]

    return sl


def keep_middle(
    arr,
):
    arr[
        :utils.half_length
    ] = 0

    arr[
        utils.half_length + 1:
    ] = 0

    return arr






def genemb(
    seq,
    k,
    w,
    df,
    pos_label="m6a_pos",
):
    fea = []

    length = (
        float(
            len(seq)
        )
        if len(seq) > 0
        else 1.0
    )

    k = int(k)

    idx = np.arange(
        k - w,
        k + w + 1,
    ).astype(
        float
    )




    rel_pos = (
        idx
        / length
    )

    fea += [
        rel_pos
    ]




    cds_info = df.get(
        "cds",
        {
            0,
            0,
        },
    )

    if (
        not isinstance(
            cds_info,
            (
                set,
                list,
                tuple,
                np.ndarray,
            ),
        )
        or len(
            cds_info
        ) == 0
    ):
        mincds = 0.0
        maxcds = 0.0

    else:

        mincds = float(
            min(
                cds_info
            )
        )

        maxcds = float(
            max(
                cds_info
            )
        )


    fea += [
        (
            idx
            >= mincds
        )
        & (
            idx
            < maxcds
        )
    ]


    fea += [
        (
            idx
            - mincds
        )
        / length
    ]


    fea += [
        (
            idx
            - maxcds
        )
        / length
    ]




    splices = sorted(
        list(
            df.get(
                "splice",
                [
                    0,
                    length,
                ],
            )
        )
    )


    fea += [
        np.isin(
            idx,
            splices,
        )
    ]




    tfea = [
        np.zeros(
            2 * w + 1
        )
        for _ in range(4)
    ]

    n_exon = (
        len(splices)
        - 1
    )

    if n_exon > 0:

        for j in range(
            n_exon
        ):

            l = splices[j]
            r = splices[
                j + 1
            ]

            cond = (
                (
                    idx
                    >= l
                )
                & (
                    idx
                    < r
                )
            )

            if np.any(cond):


                tfea[0][cond] = (
                    r - l
                ) / length


                tfea[1][cond] = (
                    j
                    / float(
                        n_exon
                    )
                )


                tfea[2][cond] = (
                    idx[cond]
                    - l
                ) / length


                tfea[3][cond] = (
                    idx[cond]
                    - r
                ) / length

    fea += tfea




    if w == 0:
        local_offset = np.zeros(
            2 * w + 1,
            dtype=float,
        )

    else:
        local_offset = (
            np.abs(
                idx - k
            )
            / float(w)
        )

    fea += [
        local_offset
    ]




    fea += [
        np.ones(
            2 * w + 1
        )
    ]




    fea += [
        np.zeros(
            2 * w + 1
        )
    ]

    result = np.asarray(
        fea,
        dtype=np.float32,
    ).T

    if result.shape != (
        2 * w + 1,
        12,
    ):
        raise ValueError(
            "genemb 输出 shape 错误："
            f"{result.shape}，"
            f"预期 ({2 * w + 1}, 12)"
        )

    return result






def genm6a(
    seq,
    k,
    w,
    df,
    pos_label="m6a_pos",
    neg_label="m6a_neg",
):
    fea = []

    idx = np.arange(
        k - w,
        k + w + 1,
    )

    parr = np.isin(
        idx,
        list(
            df[
                pos_label
            ]
        ),
    )

    narr = np.isin(
        idx,
        list(
            df[
                neg_label
            ]
        ),
    )

    fea += [
        2 * parr
        + narr
        - 1
    ]

    return np.asarray(
        fea
    ).T


def genei(
    df,
    k,
):
    sp = sorted(
        df["splice"]
    )

    sp1 = sp[::2]
    sp2 = sp[1::2]

    for i, j in zip(
        sp1,
        sp2,
    ):
        if i <= k < j:
            return 1

    return 0






def integrate_pred(
    pred,
    res,
):
    res["drach"] = res.apply(
        lambda x: sorted(
            (
                x.m6a_pos
                if x.m6a_pos
                == x.m6a_pos
                else set()
            )
            | x.m6a_neg
        ),
        axis=1,
    )

    res["drach_len"] = res.apply(
        lambda x: len(
            x.drach
        ),
        axis=1,
    )

    res["drach_len"] = np.cumsum(
        [
            0
        ]
        + res.drach_len.tolist()
    )[:-1]

    allsites = sum(
        res.apply(
            lambda x: [
                [
                    x.name,
                    i,
                    pred[
                        x.drach_len
                        + idx
                    ],
                ]
                for idx, i
                in enumerate(
                    x.drach
                )
            ],
            axis=1,
        ),
        [],
    )

    return pd.DataFrame(
        allsites,
        columns=[
            0,
            1,
            "pretrain",
        ],
    )
