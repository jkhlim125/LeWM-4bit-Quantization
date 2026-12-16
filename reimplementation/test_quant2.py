"""Unit and model-level checks for quant2 (CPU only).

1. hand-computed small tensors: weight RTN, activation fake quant, neg zero
2. QLinear / QConv2d forward == reference math, .weight still reachable
3. model application: replaced layer count, range names missing / unused,
   every swapped layer actually runs in the forward path, weight levels per
   channel, untouched parts unchanged, weight_mb vs original runs
4. range-name sanity: FP input min/max of each named layer on real data vs
   the range file (structural anchors: post-GELU min -0.17, post-SiLU min
   -0.2785, normalized pixel range [-2.118, 2.640])

Run: STABLEWM_HOME=... python -I test_quant2.py [--skip-model]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
LEWM = Path(os.environ.get('LEWM_ROOT', HERE.parent / 'lewm-quant'))
RANGES = LEWM / 'results' / 'ranges'

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import quant2  # noqa: E402

torch.set_num_threads(2)
FAILS = []


def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        FAILS.append(msg)


def close(a, b, tol=1e-6):
    return torch.allclose(torch.as_tensor(a, dtype=torch.float32),
                          torch.as_tensor(b, dtype=torch.float32), atol=tol, rtol=0)


# --------------------------------------------------------------------------
# 1. hand-computed values
# --------------------------------------------------------------------------

def test_hand():
    print('\n== 1. hand-computed values ==')
    # weight, 4-bit, qmax = 7
    # row0: max|w| = 0.7 -> scale 0.1; w/s = [7, -3.2, 1.26, 0.04]
    #        round -> [7, -3, 1, 0] -> [0.7, -0.3, 0.1, 0.0]
    # row1: max|w| = 1.4 -> scale 0.2; w/s = [-7, 2.7, -0.6, 4.45]
    #        round -> [-7, 3, -1, 4] -> [-1.4, 0.6, -0.2, 0.8]
    # row2: all zero -> scale 1e-8 -> zeros
    w = torch.tensor([[0.7, -0.32, 0.126, 0.004],
                      [-1.4, 0.54, -0.12, 0.89],
                      [0.0, 0.0, 0.0, 0.0]])
    exp = torch.tensor([[0.7, -0.3, 0.1, 0.0],
                        [-1.4, 0.6, -0.2, 0.8],
                        [0.0, 0.0, 0.0, 0.0]])
    got = quant2.rtn_weight(w, 4)
    check(close(got, exp), f'weight RTN 4-bit per-row: {got.tolist()}')

    # 2-bit weight: qmax = 1 -> values in {-s, 0, s}
    # row [0.9, -0.3, 0.5, -0.6]: s = 0.9; w/s = [1, -0.333, 0.556, -0.667]
    #   round -> [1, 0, 1, -1] -> [0.9, 0, 0.9, -0.9]
    got = quant2.rtn_weight(torch.tensor([[0.9, -0.3, 0.5, -0.6]]), 2)
    check(close(got, [[0.9, 0.0, 0.9, -0.9]]), f'weight RTN 2-bit: {got.tolist()}')

    # conv weight (out=2, in=1, 2x2), per output channel, 4-bit
    # ch0: max 1.4 -> s 0.2; [1.4, 0.33, -0.05, 0.71] / 0.2 = [7, 1.65, -0.25, 3.55]
    #      -> [7, 2, 0, 4] -> [1.4, 0.4, 0.0, 0.8]
    # ch1: max 0.07 -> s 0.01; [0.07, -0.026, 0.0, 0.012] -> [7, -2.6, 0, 1.2]
    #      -> [7, -3, 0, 1] -> [0.07, -0.03, 0.0, 0.01]
    wc = torch.tensor([[1.4, 0.33, -0.05, 0.71],
                       [0.07, -0.026, 0.0, 0.012]]).reshape(2, 1, 2, 2)
    expc = torch.tensor([[1.4, 0.4, 0.0, 0.8],
                         [0.07, -0.03, 0.0, 0.01]]).reshape(2, 1, 2, 2)
    got = quant2.rtn_weight(wc, 4)
    check(close(got, expc), f'weight RTN conv per-out-channel: {got.flatten().tolist()}')

    # activation, 2-bit: lo=-1, hi=2 -> n=3, scale=1, zp=1
    # x = [-1.7, -0.6, 0.2, 0.6, 1.4, 2.6]
    # round(x/s) = [-2, -1, 0, 1, 1, 3]; +zp -> [-1, 0, 1, 2, 2, 4]
    # clamp[0,3] -> [0, 0, 1, 2, 2, 3]; (q-zp)*s -> [-1, -1, 0, 1, 1, 2]
    s, z, n = quant2.act_qparams(-1.0, 2.0, 2)
    check(close(s, 1.0) and close(z, 1.0) and n == 3, f'act qparams 2-bit: s={s.item()} zp={z.item()} n={n}')
    x = torch.tensor([-1.7, -0.6, 0.2, 0.6, 1.4, 2.6])
    got = quant2.fake_quant_act(x, s, z, n)
    check(close(got, [-1, -1, 0, 1, 1, 2]), f'act fake quant 2-bit: {got.tolist()}')

    # activation, 4-bit: lo=-0.5, hi=1.0 -> n=15, scale=0.1, zp=5
    # x = [-0.73, -0.26, 0.04, 0.33, 0.98, 1.23]
    # x/s = [-7.3, -2.6, 0.4, 3.3, 9.8, 12.3] -> round [-7, -3, 0, 3, 10, 12]
    # +5 -> [-2, 2, 5, 8, 15, 17] -> clamp [0, 2, 5, 8, 15, 15]
    # -5 -> [-5, -3, 0, 3, 10, 10] -> *0.1 -> [-0.5, -0.3, 0, 0.3, 1.0, 1.0]
    s, z, n = quant2.act_qparams(-0.5, 1.0, 4)
    check(close(s, 0.1) and close(z, 5.0) and n == 15, f'act qparams 4-bit: s={s.item():.6f} zp={z.item()} n={n}')
    x = torch.tensor([-0.73, -0.26, 0.04, 0.33, 0.98, 1.23])
    got = quant2.fake_quant_act(x, s, z, n)
    check(close(got, [-0.5, -0.3, 0.0, 0.3, 1.0, 1.0]), f'act fake quant 4-bit: {got.tolist()}')

    # neg zero: elements with FP x < 0 -> 0, others unchanged
    # -> [0, 0, 0, 0.3, 1.0, 1.0]
    got = quant2.fake_quant_act(x, s, z, n, neg_zero=True)
    check(close(got, [0.0, 0.0, 0.0, 0.3, 1.0, 1.0]), f'act neg zero: {got.tolist()}')
    # neg zero where FP x is tiny negative but quantizes to a positive level?
    # lo=-0.2785 (SiLU min), hi=7.1234, 4-bit: s=(7.4019)/15=0.493460, zp=round(0.56438)=1
    # x=-0.01: round(-0.02026)=0 -> q=1 -> 0.0 ; x=-0.27: round(-0.547)=-1 -> q=0 -> -0.49346
    #   neg zero -> 0 for both
    s, z, n = quant2.act_qparams(-0.2785, 7.1234, 4)
    x = torch.tensor([-0.27, -0.01, 0.3, 7.5])
    plain = quant2.fake_quant_act(x, s, z, n)
    nz = quant2.fake_quant_act(x, s, z, n, neg_zero=True)
    sv = (7.1234 + 0.2785) / 15
    check(close(z, 1.0) and close(plain, [-sv, 0.0, sv, 14 * sv], 1e-5),
          f'adaLN-like range plain: zp={z.item()} {plain.tolist()}')
    check(close(nz, [0.0, 0.0, sv, 14 * sv], 1e-5), f'adaLN-like range neg zero: {nz.tolist()}')

    # scale floor: lo == hi -> scale 1e-8
    s, z, n = quant2.act_qparams(0.5, 0.5, 4)
    check(close(s, 1e-8, 1e-12), f'act scale floor 1e-8: {s.item()}')


# --------------------------------------------------------------------------
# 2. module math
# --------------------------------------------------------------------------

def test_modules():
    print('\n== 2. QLinear / QConv2d ==')
    g = torch.Generator().manual_seed(0)
    lin = nn.Linear(16, 8)
    act = quant2.act_qparams(-1.5, 2.0, 4)
    q = quant2.QLinear.from_float(lin, 4, act)
    x = torch.randn(3, 5, 16, generator=g) * 1.2
    ref = nn.functional.linear(quant2.fake_quant_act(x, *act), quant2.rtn_weight(lin.weight, 4), lin.bias)
    check(torch.equal(q(x), ref), 'QLinear forward == F.linear(fq(x), rtn(w), b)')
    check(isinstance(q, nn.Linear) and q.weight.shape == lin.weight.shape, 'QLinear is nn.Linear, weight reachable')
    check(q.calls == 1, f'QLinear call counter = {q.calls}')
    uniq = max(len(torch.unique(r)) for r in q.weight)
    check(uniq <= 15, f'QLinear max distinct weight levels per row = {uniq} (<= 15)')

    conv = nn.Conv2d(3, 6, kernel_size=4, stride=4)
    act = quant2.act_qparams(-2.1179, 2.64, 4)
    qc = quant2.QConv2d.from_float(conv, 4, act)
    xi = torch.randn(2, 3, 16, 16, generator=g) * 1.5
    ref = nn.functional.conv2d(quant2.fake_quant_act(xi, *act), quant2.rtn_weight(conv.weight, 4), conv.bias, stride=4)
    check(torch.equal(qc(xi), ref), 'QConv2d forward == conv2d(fq(x), rtn(w), b)')

    # weight-only and act-only
    qw = quant2.QLinear.from_float(lin, 4, None)
    check(torch.equal(qw(x), nn.functional.linear(x, quant2.rtn_weight(lin.weight, 4), lin.bias)), 'weight-only QLinear')
    qa = quant2.QLinear.from_float(lin, None, quant2.act_qparams(-1, 1, 4))
    check(torch.equal(qa.weight, lin.weight), 'act-only QLinear keeps FP weight')


# --------------------------------------------------------------------------
# 3./4. model level
# --------------------------------------------------------------------------

def load_model(name):
    import stable_worldmodel as swm
    m = swm.wm.utils.load_pretrained(name)
    m.eval()
    m.requires_grad_(False)
    return m


def img_batch(h5name, n=16, seed=0):
    import h5py
    import stable_pretraining as spt
    from torchvision.transforms import v2 as T
    f = h5py.File(Path(os.environ['STABLEWM_HOME']) / 'datasets' / f'{h5name}.h5', 'r')
    N = f['pixels'].shape[0]
    idx = np.sort(np.random.default_rng(seed).choice(N, size=n, replace=False))
    px = f['pixels'][idx]  # (n, 224, 224, 3) uint8
    tf = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True),
                    T.Normalize(**spt.data.dataset_stats.ImageNet), T.Resize(size=224)])
    return torch.stack([tf(torch.from_numpy(p).permute(2, 0, 1)) for p in px])


def report_application(rep, label):
    print(f'[{label}] targets={rep["n_targets"]} replaced={rep["n_replaced"]} '
          f'qmodules={rep["n_qmodules"]} per_part={rep["per_part"]}')
    print(f'[{label}] range names missing for targets: {rep["missing_range"]}')
    print(f'[{label}] range names not used (extra): {rep["unused_range"]}')
    print(f'[{label}] bits mismatch: {rep["bits_mismatch"]}')
    print(f'[{label}] neg-zero layers: {len(rep["neg_zero_layers"])} {rep["neg_zero_layers"][:2]}...')


def range_sanity(model, ranges, label):
    """Compare recorded FP input min/max with file (lo, hi) per layer."""
    worst = []
    anchors = {'gelu': [], 'silu': [], 'pix': []}
    for n, m in quant2.qmodules(model):
        if m.obs_min is None:
            continue
        lo, hi = float(ranges[n][0]), float(ranges[n][1])
        width = hi - lo
        dev = max(abs(m.obs_min - lo), abs(m.obs_max - hi)) / max(width, 1e-8)
        clip = (m.clip_lo + m.clip_hi) / max(m.numel_seen, 1)
        worst.append((dev, n, lo, hi, m.obs_min, m.obs_max, clip))
        if n.endswith('mlp.fc2') or n.endswith('mlp.net.4'):
            anchors['gelu'].append((n, lo, m.obs_min))
        if 'adaLN_modulation' in n or n == 'action_encoder.embed.2':
            anchors['silu'].append((n, lo, m.obs_min))
        if n.endswith('patch_embeddings.projection'):
            anchors['pix'].append((n, lo, hi, m.obs_min, m.obs_max))
    worst.sort(reverse=True)
    print(f'[{label}] layers compared: {len(worst)}; median rel dev '
          f'{np.median([w[0] for w in worst]):.3f}; median clip frac '
          f'{np.median([w[6] for w in worst]):.2e}')
    print(f'[{label}] 5 largest |obs - file| / (hi - lo):')
    for dev, n, lo, hi, omin, omax, clip in worst[:5]:
        print(f'    {dev:.3f} {n}: file [{lo:.3f}, {hi:.3f}] obs [{omin:.3f}, {omax:.3f}] clip {clip:.2e}')
    if anchors['gelu']:
        los = [a[1] for a in anchors['gelu']]
        check(all(abs(v + 0.17) < 0.01 for v in los),
              f'[{label}] post-GELU layers file lo all ~ -0.17 ({len(los)} layers, min {min(los):.4f} max {max(los):.4f})')
    if anchors['silu']:
        los = [a[1] for a in anchors['silu']]
        check(all(abs(v + 0.2785) < 0.01 for v in los),
              f'[{label}] post-SiLU layers file lo all ~ -0.2785 ({len(los)} layers, min {min(los):.4f} max {max(los):.4f})')
    if anchors['pix']:
        n, lo, hi, omin, omax = anchors['pix'][0]
        check(abs(lo + 2.1179) < 1e-3 and abs(hi - 2.64) < 1e-3,
              f'[{label}] patch conv file range = normalized pixel range [{lo:.4f}, {hi:.4f}] (obs [{omin:.4f}, {omax:.4f}])')
    # other-layer-swap detector: file range should overlap the observed one
    bad = [w for w in worst if w[0] > 1.0]
    check(not bad, f'[{label}] no layer with |obs - file| > (hi - lo): {[w[1] for w in bad][:5]}')


def test_model_encoder_tworoom():
    print('\n== 3. TwoRoom encoder W4A4 (enc_w4a4_tworoom.pt) ==')
    fp = load_model('lewm_tworoom')
    m = load_model('lewm_tworoom')
    ranges = quant2.load_ranges(RANGES / 'enc_w4a4_tworoom.pt')
    rep = quant2.apply_quant(m, ['encoder'], wbits=4, abits=4, ranges=ranges)
    report_application(rep, 'enc')
    check(rep['n_replaced'] == 73 and rep['n_qmodules'] == 73, 'encoder: 73 layers replaced')
    check(not rep['missing_range'] and not rep['unused_range'], 'encoder: range names == target names')

    # untouched parts identical, touched weights quantized
    fsd, qsd = fp.state_dict(), m.state_dict()
    diff_keys = [k for k in fsd if not torch.equal(fsd[k], qsd[k])]
    check(all(k.startswith('encoder.') and k.endswith('.weight') for k in diff_keys),
          f'only encoder weights changed ({len(diff_keys)} tensors)')
    check(set(qsd) - set(fsd) == {k for k in qsd if k.endswith('act_scale') or k.endswith('act_zp')},
          'new state keys are only act_scale / act_zp buffers')
    lv = max(len(torch.unique(r)) for _, mm in quant2.qmodules(m) for r in mm.weight.reshape(mm.weight.shape[0], -1))
    check(lv <= 15, f'max distinct weight levels per output channel = {lv} (<= 15)')
    wmb = quant2.weight_mb(m)
    check(abs(quant2.weight_mb(fp) - 36.069) < 1e-3, f'weight_mb FP = {quant2.weight_mb(fp)} (original 36.069)')
    check(abs(wmb - 27.979) < 1e-3, f'weight_mb encoder W4 = {wmb} (original rb_enc_w4a4 27.979)')

    # forward path: every swapped layer runs, with recording
    x = img_batch('tworoom', n=16)
    for _, mm in quant2.qmodules(m):
        mm.record = True
        mm.act_enabled = False  # record FP inputs (weights already RTN)
    with torch.no_grad():
        m.encode({'pixels': x[:, None]})
    calls = {n: mm.calls for n, mm in quant2.qmodules(m)}
    check(all(c == 1 for c in calls.values()), f'each swapped encoder layer called once per encode ({set(calls.values())})')
    range_sanity(m, ranges, 'enc-tworoom')

    # quant on vs off changes embeddings; FP vs quant distance
    for _, mm in quant2.qmodules(m):
        mm.record = False
        mm.act_enabled = True
    with torch.no_grad():
        e_fp = fp.encode({'pixels': x[:, None]})['emb']
        e_q = m.encode({'pixels': x[:, None]})['emb']
        for _, mm in quant2.qmodules(m):
            mm.act_enabled = False
        e_w = m.encode({'pixels': x[:, None]})['emb']
    cos = nn.functional.cosine_similarity(e_fp.flatten(1), e_q.flatten(1)).mean().item()
    cos_w = nn.functional.cosine_similarity(e_fp.flatten(1), e_w.flatten(1)).mean().item()
    print(f'[enc] cos(FP emb, W4A4 emb) = {cos:.4f}; cos(FP emb, W4-only emb) = {cos_w:.4f}')
    check(cos < 0.99999, 'W4A4 changes the embedding')


def predictor_batch(model, h5name, n_frames=8, S=16, seed=0):
    """Run one planning-style rollout: real start frame, CEM-like N(0,1)
    action candidates in normalized block space (horizon 5, block 5x2=10)."""
    g = torch.Generator().manual_seed(seed)
    x = img_batch(h5name, n=n_frames, seed=seed)
    B = n_frames
    info = {'pixels': x[:, None, None].expand(B, S, 1, *x.shape[1:])}
    cand = torch.randn(B, S, 5, 10, generator=g)
    with torch.no_grad():
        out = model.rollout(info, cand)
    return out['predicted_emb']


def test_model_predictor_pusht():
    print('\n== 4. PushT predictor W4A4 (pred_w4a4_pusht.pt, pcal/pusht_pred_c4_7.pt, neg zero) ==')
    fp = load_model('lewm_pusht')
    for fname, nz in [('pred_w4a4_pusht.pt', None), ('pcal/pusht_pred_c4_7.pt', None),
                      ('pred_w4a4_pusht.pt', 'adaLN_modulation')]:
        label = f'pred:{fname}' + (':negzero' if nz else '')
        m = load_model('lewm_pusht')
        ranges = quant2.load_ranges(RANGES / fname)
        rep = quant2.apply_quant(m, ['predictor'], wbits=4, abits=4, ranges=ranges, neg_zero_substr=nz)
        report_application(rep, label)
        check(rep['n_replaced'] == 30 and rep['n_qmodules'] == 30, f'{label}: 30 layers replaced')
        check(not rep['missing_range'] and not rep['unused_range'], f'{label}: range names == target names')
        if nz:
            check(len(rep['neg_zero_layers']) == 6 and all(n.endswith('adaLN_modulation.1') for n in rep['neg_zero_layers']),
                  f'{label}: neg zero on exactly 6 adaLN_modulation.1 layers')
        wmb = quant2.weight_mb(m)
        check(abs(wmb - 20.002) < 1e-3, f'{label}: weight_mb = {wmb} (original 20.002)')
        fsd, qsd = fp.state_dict(), m.state_dict()
        diff_keys = [k for k in fsd if not torch.equal(fsd[k], qsd[k])]
        check(all(k.startswith('predictor.') and k.endswith('.weight') for k in diff_keys),
              f'{label}: only predictor weights changed ({len(diff_keys)} tensors)')

        for _, mm in quant2.qmodules(m):
            mm.record = True
            mm.act_enabled = False
        predictor_batch(m, 'pusht_expert_train')
        calls = {n: mm.calls for n, mm in quant2.qmodules(m)}
        # 5 rollout steps -> each predictor layer called 5 times
        check(all(c == 5 for c in calls.values()), f'{label}: each swapped predictor layer called 5x in a 5-step rollout ({set(calls.values())})')
        if not nz:
            range_sanity(m, ranges, label)
        for _, mm in quant2.qmodules(m):
            mm.record = False
            mm.act_enabled = True
        with torch.no_grad():
            p_fp = predictor_batch(fp, 'pusht_expert_train')
            p_q = predictor_batch(m, 'pusht_expert_train')
        d = (p_fp[:, :, -1] - p_q[:, :, -1]).pow(2).sum(-1).mean().item()
        print(f'[{label}] mean ||pred_FP - pred_Q||^2 at last step = {d:.3f}')

    # neg zero differs from plain only through adaLN inputs
    m1 = load_model('lewm_pusht')
    m2 = load_model('lewm_pusht')
    r = quant2.load_ranges(RANGES / 'pred_w4a4_pusht.pt')
    quant2.apply_quant(m1, ['predictor'], 4, 4, r)
    quant2.apply_quant(m2, ['predictor'], 4, 4, r, neg_zero_substr='adaLN_modulation')
    with torch.no_grad():
        a = predictor_batch(m1, 'pusht_expert_train')
        b = predictor_batch(m2, 'pusht_expert_train')
    check(not torch.equal(a, b), 'neg zero changes predictor output vs plain W4A4')
    # check the adaLN input really contains negative elements that matter
    lay = m2.get_submodule('predictor.transformer.layers.0.adaLN_modulation.1')
    s, z, n = lay.act_scale, lay.act_zp, lay.act_n
    print(f'[negzero] layer0 adaLN act scale={s.item():.5f} zp={z.item()} n={n}: '
          f'negative FP inputs map to level {(-z * s).item():.4f} (one step below 0) or 0')


def test_sampling_pop():
    print('\n== 5. start sampling: le-wm minus1 vs library full ==')
    import h5py
    for h5name, col in [('tworoom', 'ep_idx'), ('pusht_expert_train', 'episode_idx')]:
        f = h5py.File(Path(os.environ['STABLEWM_HOME']) / 'datasets' / f'{h5name}.h5', 'r')
        ep = f[col][:]
        st = f['step_idx'][:]
        lens = f['ep_len'][:]
        ep_ids = np.unique(ep)
        # episode length as in eval.py: max(step_idx)+1 per episode
        maxstep = np.zeros(ep_ids.max() + 1, dtype=np.int64)
        np.maximum.at(maxstep, ep, st)
        max_start = maxstep + 1 - 25 - 1
        valid = np.nonzero(st <= max_start[ep])[0]
        a = np.sort(valid[np.random.default_rng(42).choice(len(valid) - 1, 50, replace=False)])
        b = np.sort(valid[np.random.default_rng(42).choice(len(valid), 50, replace=False)])
        print(f'[{h5name}] valid={len(valid)} ep_len sum={lens.sum()} rows={len(ep)}; '
              f'seed42 start rows equal in {int((a == b).sum())}/50 positions')


if __name__ == '__main__':
    test_hand()
    test_modules()
    if '--skip-model' not in sys.argv:
        test_model_encoder_tworoom()
        test_model_predictor_pusht()
        test_sampling_pop()
    print('\nFAILS:', len(FAILS))
    for f in FAILS:
        print('  ', f)
    sys.exit(1 if FAILS else 0)
