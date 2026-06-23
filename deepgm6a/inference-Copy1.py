import subprocess
import torch
import pandas as pd
import numpy as np
import os

from . import * # 显式导入新模型类，防止报错
from .model import DeepGm6A_Ensemble

def blast(fa, name, db, blast_path):
    # 加载数据库索引文件
    try:
        sdf = utils.load(f'{db}.df')
    except Exception as e:
        print(f"❌ Error loading DB: {db}.df - {e}")
        return pd.DataFrame()

    echop = subprocess.Popen(['echo', '-e', f'>query\n{fa}'], stdout=subprocess.PIPE)
    try:
        # 调用 blastn
        res = subprocess.check_output([
            f'{blast_path}/blastn', '-db', f'{db}', '-max_target_seqs', '1', 
            '-num_threads', '35', '-outfmt', '6 sacc'
        ], stdin=echop.stdout)
    except subprocess.CalledProcessError:
        return pd.DataFrame()

    if not res: return pd.DataFrame()
    ref = res.decode().strip().split('\n')[0]
    
    if ref not in sdf.index:
        matches = [k for k in sdf.index if str(ref) in str(k)]
        if not matches: return pd.DataFrame()
        ref = matches[0]

    refsdf = sdf.loc[ref]
    # 使用 preprocess 里的 get_drach
    quepos = list(get_drach(fa, DRACH_PAT))
    if not quepos: return pd.DataFrame()

    eval_list = []
    for p in quepos:
        eval_list.append({
            'trans': f"{name} to {ref}",
            'pos': p,
            'label': 0,
            'seq': fa,
            'splice': refsdf['splice'], 
            'cds': refsdf['cds'],        
            'length': len(fa),
            'min': refsdf.get('min', 0),
            'max': refsdf.get('max', len(fa)),
            'grp': f"{name}_{p}"
        })
    return pd.DataFrame(eval_list)

def inference(seqs_str, blast_path, db, model_path, lsep='\n'):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    current_mode = 'full' if 'full' in model_path.lower() else 'seqonly'
    if 'genomeonly' in model_path.lower(): current_mode = 'genomeonly'
    
    print(f"--- Running Inference (DeepGm6A) | Mode: {current_mode} ---")
    
    # 加载模型权重
    model_data = torch.load(model_path, weights_only=False, map_location=device)
    
    # [关键修改] 使用新类名 DeepGm6A_Ensemble
    model = DeepGm6A_Ensemble(mode=current_mode).to(device)
    
    if isinstance(model_data, dict):
        model.load_state_dict(model_data)
    elif hasattr(model_data, 'state_dict'):
        model.load_state_dict(model_data.state_dict())
    else:
        # 如果保存的是整个对象，虽然类名改了，但结构一样通常能兼容
        # 但建议还是尽量加载 state_dict
        try:
            model = model_data.to(device)
        except:
            print("⚠️ Warning: Loading full model object failed, trying state_dict...")
            model.load_state_dict(model_data.state_dict())
            
    model.eval()

    evaldfs = []
    # 处理输入序列字符串
    if '>' in seqs_str:
        seq_blocks = seqs_str.split('>')
    else:
        # 兼容纯序列或不同格式
        seq_blocks = ['temp\n' + seqs_str]

    for block in seq_blocks:
        if not block.strip(): continue
        lines = block.strip().split(lsep)
        # 处理可能没有 > 的情况
        if len(lines) > 1:
            name = lines[0].split()[0]
            seq_content = ''.join(lines[1:]).strip().upper()
        else:
            name = "query"
            seq_content = lines[0].strip().upper()
        
        evaldf = blast(seq_content, name, db=db, blast_path=blast_path)
        if evaldf.empty: continue

        # [保持原样] 数据转换
        evalds, grpidx = df2ds_multi(evaldf, return_grp=True, mode=current_mode)
        evaldl = ds2dl(evalds, drop_last=False, num_workers=0, shuffle=False, batch_size=32)
        
        with torch.no_grad():
            # [保持原样] 预测循环
            preds, _ = pred_loop(evaldl, model, device=device)
            probs = np.array(preds) 
            if probs.max() > 1.01 or probs.min() < -0.01:
                probs = torch.sigmoid(torch.tensor(probs).float()).numpy()

        res_df = evaldf.set_index('grp').loc[grpidx].copy()
        res_df['pred'] = probs
        evaldfs.append(res_df)
        print(f"✅ Predicted: {name} (Sites: {len(res_df)})")

    return pd.concat(evaldfs) if evaldfs else pd.DataFrame()

def inference_warpper(args):
    if not os.path.exists(args.fasta):
        print(f"❌ [Error] Fasta file not found: {args.fasta}")
        return
    
    # 读取整个 fasta 文件内容
    with open(args.fasta) as f:
        content = f.read()
        
    res = inference(content, blast_path=args.blast, db=args.db, model_path=args.model)
    
    if not res.empty:
        # 结果置信度分级
        def get_confidence(p):
            if p >= 0.9: return "Very High"
            if p >= 0.7: return "High"
            if p >= 0.5: return "Moderate"
            return "Low"

        res['Confidence'] = res['pred'].apply(get_confidence)
        # 阈值判定
        res['is_m6A'] = (res['pred'] >= 0.7).astype(int)

        output_cols = ['trans', 'pos', 'pred', 'Confidence', 'is_m6A']
        final_cols = [c for c in output_cols if c in res.columns]
        
        # 自动创建输出目录
        out_dir = os.path.dirname(args.out)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir)

        res[final_cols].to_csv(args.out, index=False)
        print(f"🚀 Prediction completed! Results Saved: {args.out}")
    else:
        print(f"⚠️ No sites predicted for {args.fasta}.")