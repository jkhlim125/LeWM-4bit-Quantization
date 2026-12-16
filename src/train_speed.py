"""slim LeWM training speed. Runs training steps on random inputs to measure compute-only sec/step and peak memory.
Data loading time is measured separately (--io). Follows the original training loss (MSE + 0.09·SIGReg, knots 17, proj 1024) and batch layout (4 frames).
Usage: python src/train_speed.py <config> [--bs 128] [--steps 60] [--device mps] [--count_only]
"""
import argparse, json, os, sys, time, torch, numpy as np
from transformers import ViTConfig, ViTModel
from stable_worldmodel.wm.lewm import LeWM
from stable_worldmodel.wm.lewm.module import Predictor, Embedder, MLP
from stable_worldmodel.wm.loss import SIGReg

CFGS = {
  # original: encoder ViT-tiny (12 layers), predictor depth 6 heads 16 dim_head 64 mlp 2048, MLP hidden 2048
  'orig':    dict(enc_layers=12, enc_hidden=192, enc_heads=3, enc_mlp=768, patch=14, p_depth=6, p_heads=16, p_dh=64, p_mlp=2048, mlp_h=2048),
  'slim_w8': dict(enc_layers=8,  enc_hidden=192, enc_heads=3, enc_mlp=768, patch=14, p_depth=6, p_heads=8,  p_dh=48, p_mlp=768,  mlp_h=768),
  'slim_w4': dict(enc_layers=4,  enc_hidden=192, enc_heads=3, enc_mlp=768, patch=14, p_depth=4, p_heads=4,  p_dh=32, p_mlp=768,  mlp_h=384),
  'slim_w3': dict(enc_layers=4,  enc_hidden=160, enc_heads=4, enc_mlp=640, patch=14, p_depth=3, p_heads=4,  p_dh=32, p_mlp=640,  mlp_h=320),
  'slim_w4_p28': dict(enc_layers=4, enc_hidden=192, enc_heads=3, enc_mlp=768, patch=28, p_depth=4, p_heads=4, p_dh=32, p_mlp=768, mlp_h=384),
}

def build(c, emb=192):
    enc = ViTModel(ViTConfig(hidden_size=c['enc_hidden'], num_hidden_layers=c['enc_layers'], num_attention_heads=c['enc_heads'],
                             intermediate_size=c['enc_mlp'], image_size=224, patch_size=c['patch']), add_pooling_layer=False)
    norm = lambda d: torch.nn.BatchNorm1d(d)
    return LeWM(encoder=enc,
                predictor=Predictor(num_frames=3, input_dim=emb, hidden_dim=emb, output_dim=emb, depth=c['p_depth'], heads=c['p_heads'],
                                    mlp_dim=c['p_mlp'], dim_head=c['p_dh'], dropout=0.1, emb_dropout=0.0),
                action_encoder=Embedder(input_dim=10, emb_dim=emb),
                projector=MLP(input_dim=c['enc_hidden'], output_dim=emb, hidden_dim=c['mlp_h'], norm_fn=norm),
                pred_proj=MLP(input_dim=emb, output_dim=emb, hidden_dim=c['mlp_h'], norm_fn=norm))

def parts(m):
    return {n: round(sum(p.numel() for p in c.parameters())/1e6, 3) for n, c in m.named_children()}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cfg'); ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--steps', type=int, default=60); ap.add_argument('--device', default='mps'); ap.add_argument('--count_only', action='store_true')
    a = ap.parse_args()
    m = build(CFGS[a.cfg]); tot = sum(p.numel() for p in m.parameters())
    info = dict(cfg=a.cfg, params_M=round(tot/1e6, 3), fp16_MB=round(tot*2/1e6, 2), parts=parts(m))
    if a.count_only:
        print(json.dumps(info)); sys.exit()
    dev = a.device; m = m.to(dev).train()
    sig = SIGReg(knots=17, num_proj=1024).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-5, weight_decay=1e-3)
    B, T = a.bs, 4
    px = torch.randn(B, T, 3, 224, 224, device=dev); ac = torch.randn(B, T, 10, device=dev)
    times = []
    for s in range(a.steps):
        t0 = time.time()
        out = m.encode({'pixels': px, 'action': ac})
        emb, act = out['emb'], out['act_emb']
        pred = m.predict(emb[:, :3], act[:, :3])
        loss = (pred - emb[:, 1:]).pow(2).mean() + 0.09 * sig(emb.transpose(0, 1))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if dev == 'mps': torch.mps.synchronize()
        times.append(time.time() - t0)
    st = float(np.median(times[5:]))
    info.update(device=dev, bs=B, steps=a.steps, sec_per_step=round(st, 3),
                # estimated TwoRoom training samples: about 770k start points (=10,000 × (92−15)) × train 0.9, divided by batch
                steps_per_epoch_tworoom=int(10000*(92-15)*0.9/B), hours_10ep_tworoom=round(st*int(10000*(92-15)*0.9/B)*10/3600, 2),
                time=time.strftime('%Y-%m-%d %H:%M'))
    os.makedirs('results', exist_ok=True)
    open('results/train_speed.jsonl', 'a').write(json.dumps(info) + '\n')
    print('[speed]', json.dumps(info))
