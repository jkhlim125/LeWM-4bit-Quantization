"""Three result figures for 2026-11-24. Reads only results.jsonl; no heavy computation.

1. fig_realign_grid.png: encoder (FP/W4A4) × predictor (original / retrained on FP / realigned to quantized), TwoRoom
2. fig_goal_2x2.png: observation encoder × goal encoder precision, TwoRoom, original predictor
3. fig_pusht_components.png: PushT per-component W4A4 and equal-memory combinations
Bar = seed mean, dot = one seed. Colors are the first three of the dataviz default palette (an order checked for CVD on all pairs).
"""
import json, statistics as st
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
C1, C2, C3 = '#2a78d6', '#eb6834', '#1baf7a'
rows = {}
for line in open('results/results.jsonl'):
    r = json.loads(line); rows[r['name']] = r


def seeds(prefix):
    out = {}
    for n, r in rows.items():
        if n == prefix or (n.startswith(prefix + '_s') and n[len(prefix) + 2:].isdigit()):
            out[r['seed']] = r['success_rate']
    return [out[k] for k in sorted(out)]


def style(ax, ylabel):
    ax.set_facecolor(SURF)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']: ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_ylim(0, 105); ax.set_ylabel(ylabel, color=INK2, fontsize=8.5)


def grouped(ax, groups, series, colors, data, width=0.24):
    """groups: x group names, series: bar names within a group, data[g][s] = list of seed values"""
    n = len(series)
    for j, (s, c) in enumerate(zip(series, colors)):
        for i, g in enumerate(groups):
            v = data[g][s]
            if not v: continue
            x = i + (j - (n - 1) / 2) * (width + 0.03)
            m = st.mean(v)
            ax.bar(x, m, width, color=c, label=s if i == 0 else None, edgecolor=SURF, linewidth=1)
            ax.scatter([x] * len(v), v, s=9, color=INK, zorder=3, linewidths=0)
            ax.text(x, max(v + [m]) + 2.5, f'{m:.0f}', ha='center', va='bottom', fontsize=7.5, color=INK)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups, fontsize=8.5, color=INK)


fig, ax = plt.subplots(figsize=(6.4, 3.6), facecolor=SURF)
G = ['FP encoder', 'encoder W4A4']
S = ['original predictor', 'fine-tuned on FP emb.', 'fine-tuned on W4A4 emb.']
D = {'FP encoder': {S[0]: seeds('fp_n10'), S[1]: seeds('rc_fp'), S[2]: seeds('re_fp')},
     'encoder W4A4': {S[0]: seeds('rb_enc_w4a4'), S[1]: seeds('rc_enc_w4a4'), S[2]: seeds('re_enc_w4a4')}}
style(ax, 'TwoRoom planning success (%)'); grouped(ax, G, S, [C1, C2, C3], D)
n = {g: {s: len(D[g][s]) for s in S} for g in G}
ax.legend(fontsize=7.5, frameon=False, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.28), labelcolor=INK)
k = sorted({c for v in n.values() for c in v.values()})
ax.set_title(f'Predictor fine-tuning with frozen encoder ({"/".join(map(str, k))} seeds x 50 episodes per bar, dots = seeds)', fontsize=8.5, color=INK)
plt.tight_layout(); plt.savefig('results/fig_realign_grid.png', dpi=170, facecolor=SURF); plt.close()

fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.6), facecolor=SURF, sharey=True)
G = ['observation: FP', 'observation: W4A4']
S = ['goal: FP', 'goal: W4A4']
for ax, (env, fpn, gq, gf, both) in zip(axs, [('TwoRoom', 'fp_n10', 'gq_fp', 'gfp_enc_w4a4', 'rb_enc_w4a4'),
                                              ('PushT', 'pusht_fp', 'pusht_gq_fp', 'pusht_gfp_enc_w4a4', 'pusht_rb_enc_w4a4')]):
    D = {G[0]: {S[0]: seeds(fpn), S[1]: seeds(gq)}, G[1]: {S[0]: seeds(gf), S[1]: seeds(both)}}
    style(ax, 'planning success (%)' if env == 'TwoRoom' else ''); grouped(ax, G, S, [C1, C2], D, width=0.3)
    ax.set_title(env, fontsize=9, color=INK)
axs[0].legend(fontsize=7.5, frameon=False, loc='lower center', ncol=2, bbox_to_anchor=(1.05, -0.3), labelcolor=INK)
fig.suptitle('Where encoder W4A4 hurts: observation vs goal encoding (3 seeds x 50 episodes, dots = seeds)', fontsize=9, color=INK)
plt.tight_layout(); plt.savefig('results/fig_goal_2x2.png', dpi=170, facecolor=SURF); plt.close()

fig, ax = plt.subplots(figsize=(7.4, 3.6), facecolor=SURF)
def vals(names):
    return [rows[n]['success_rate'] for n in names if n in rows]
cfg = [(['pusht_fp', 'pusht_fp_s43', 'pusht_fp_s44'], 'FP16', C1),
       (['pusht_pred_w4a4_ro_s42', 'pusht_pred_w4a4_ri_s43', 'pusht_pred_w4a4_ri_s44'], 'predictor W4A4\n(fixed ranges)', C1),
       (['pusht_pred_w4a4', 'pusht_pred_w4a4_s43', 'pusht_pred_w4a4_s44'], 'predictor W4A4\n(per-seed calib.)', C2),
       (['pusht_rb_enc_w4a4_s42', 'pusht_rb_enc_w4a4_s43', 'pusht_rb_enc_w4a4_s44'], 'encoder W4A4\n(fixed ranges)', C1),
       (['pusht_all_w4a4', 'pusht_all_w4a4_s43', 'pusht_all_w4a4_s44'], 'all W4A4\n(per-seed calib.)', C2),
       (['pusht_mixA', 'pusht_mixA_s43', 'pusht_mixA_s44'], 'enc W6A8 + pred W3A4\n(per-seed calib.)', C2)]
style(ax, 'PushT planning success (%)')
for i, (names, lab, col) in enumerate(cfg):
    v = vals(names)
    if not v: continue
    m = st.mean(v); mb = rows[[n for n in names if n in rows][0]]['weight_mb']
    ax.bar(i, m, 0.55, color=col, edgecolor=SURF, linewidth=1)
    ax.scatter([i] * len(v), v, s=9, color=INK, zorder=3, linewidths=0)
    ax.text(i, max(v + [m]) + 2.5, f'{m:.0f}%\n{mb:.1f} MB', ha='center', va='bottom', fontsize=7, color=INK)
ax.set_xticks(range(len(cfg))); ax.set_xticklabels([l for _, l, _ in cfg], fontsize=7.2, color=INK)
ax.set_ylim(0, 118)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C1, label='fixed activation ranges / FP'), Patch(color=C2, label='ranges re-calibrated per seed')],
          fontsize=7, frameon=False, loc='upper right', labelcolor=INK)
ax.set_title('PushT, CEM 30, 3 seeds x 50 episodes (dots = seeds)', fontsize=8.5, color=INK)
plt.tight_layout(); plt.savefig('results/fig_pusht_components.png', dpi=170, facecolor=SURF); plt.close()
print('ok')
