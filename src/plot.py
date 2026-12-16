"""Build tables and figures from results.jsonl and measure.jsonl. No heavy computation."""
import json, math, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = [json.loads(l) for l in open('results/results.jsonl')]
R = [r for r in R if r['episodes'] == 50]
M = {json.loads(l)['name']: json.loads(l) for l in open('results/measure.jsonl')} if os.path.exists('results/measure.jsonl') else {}
def se(p, n=50): return 100 * math.sqrt(p/100 * (1 - p/100) / n)
rows = []
for r in R:
    q = r['quant'] or {}
    rows.append((r['name'], r['n_steps'], q.get('wbits'), q.get('abits'), ','.join(q.get('parts', ['all'])) if q else 'FP',
                 r['success_rate'], round(se(r['success_rate']), 1), r['weight_mb'], r['eval_time_s']))
with open('results/summary.md', 'w') as f:
    f.write('| name | CEM | W | A | parts | success rate | std. error | weight MB | eval s |\n|---|---|---|---|---|---|---|---|---|\n')
    for x in rows: f.write('| ' + ' | '.join('' if v is None else str(v) for v in x) + ' |\n')
    if M:
        f.write('\n| measure | median 1-5 step rel. error | encoder cos | mean embedding std | kurtosis |\n|---|---|---|---|---|\n')
        for k, m in M.items():
            f.write(f"| {k} | {m['rel_err_median']} | {m['enc_cos_mean']} | {m['emb_std_mean']} | {m['emb_kurtosis']} |\n")
print(open('results/summary.md').read())
# Figure 1: CEM 10 success-rate bars
n10 = [r for r in R if r['n_steps'] == 10]
if n10:
    fig, ax = plt.subplots(figsize=(max(6, len(n10) * 0.9), 3.6))
    names = [r['name'].replace('_n10', '') for r in n10]; vals = [r['success_rate'] for r in n10]
    ax.bar(range(len(n10)), vals, yerr=[se(v) for v in vals], color=['#888' if 'fp' in n else '#c44' for n in names], capsize=3)
    for i, v in enumerate(vals): ax.text(i, v + 2, f'{v:.0f}', ha='center', fontsize=8)
    ax.set_xticks(range(len(n10))); ax.set_xticklabels(names, rotation=40, ha='right', fontsize=8)
    ax.set_ylabel('TwoRoom success (%)'); ax.set_ylim(0, 105); ax.axhline(86, ls='--', c='#888', lw=0.8)
    ax.set_title('LeWM fake quantization, TwoRoom, 50 episodes, CEM 10 iters (error bar = 1 s.e.)', fontsize=9)
    plt.tight_layout(); plt.savefig('results/fig_success.png', dpi=160); plt.close()
# Figure 2: rollout relative error
if M:
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for k, m in M.items():
        if k.startswith('m_') and 'check' not in k and 'smoke' not in k:
            ax.plot(range(1, 6), m['rel_err_median'], marker='o', label=k[2:])
    ax.set_xlabel('rollout step (1 step = 5 env steps)'); ax.set_ylabel('median ||z_hat - z||^2 / ||z||^2'); ax.set_yscale('log')
    ax.legend(fontsize=7, ncol=2); ax.set_title('Prediction error vs FP-encoded future, 512 sequences', fontsize=9)
    plt.tight_layout(); plt.savefig('results/fig_rollout.png', dpi=160); plt.close()
