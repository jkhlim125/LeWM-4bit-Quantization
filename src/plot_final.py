"""Two figures averaged over three seeds (42, 43, 44). No heavy computation."""
import json, collections, statistics as st
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=[json.loads(l) for l in open('results/results.jsonl')]
S=collections.defaultdict(dict); MB={}
for r in R:
    if r['episodes']!=50 or r['n_steps']!=10: continue
    k=r['name'].replace('_s43','').replace('_s44',''); S[k][r['seed']]=r['success_rate']; MB[k]=r['weight_mb']
order=[('fp_n10','FP16'),('pred_w4a4_n10','predictor W4A4'),('enc_w4a4_n10','encoder W4A4'),('all_w4a4_n10','all W4A4'),
       ('mix0_e4p4r4_ea8_n10','all W4 (enc A8)'),('mixA_e6p3r4_n10','enc W6 + pred W3')]
fig,ax=plt.subplots(figsize=(7.2,3.8))
for i,(k,lab) in enumerate(order):
    v=[S[k][s] for s in (42,43,44) if s in S[k]]; m=st.mean(v)
    c='#777' if k=='fp_n10' else ('#2a7' if k.startswith('mixA') else '#c55')
    ax.bar(i,m,color=c,alpha=0.85); ax.scatter([i]*len(v),v,color='k',s=10,zorder=3)
    ax.text(i,m+3,f'{m:.1f}%\n{MB[k]:.1f} MB',ha='center',fontsize=7.5)
ax.set_xticks(range(len(order))); ax.set_xticklabels([l for _,l in order],rotation=20,ha='right',fontsize=8)
ax.set_ylim(0,110); ax.set_ylabel('TwoRoom planning success (%)')
ax.set_title('LeWM fake quantization on M1: 3 seeds x 50 episodes (dots = seeds)',fontsize=9)
plt.tight_layout(); plt.savefig('results/fig_success_3seed.png',dpi=170); plt.close()
M={json.loads(l)['name']:json.loads(l) for l in open('results/measure.jsonl')}
fig,axs=plt.subplots(1,2,figsize=(9.5,3.6),sharey=True)
cur=[('m_fp','FP16','#777'),('m_pred_w4a4_self','predictor W4A4','#36c'),('m_enc_w4a4_self','encoder W4A4','#c55'),('m_all_w4a4_self','all W4A4','#a3a')]
for k,lab,c in cur:
    axs[0].plot(range(1,6),M[k]['rel_err_median'],marker='o',color=c,label=lab)
    axs[1].plot(range(1,6),M[k].get('rel_err_self_median',M[k]['rel_err_median']),marker='o',color=c,label=lab)
axs[0].set_title('target = FP encoder embedding',fontsize=9); axs[1].set_title('target = same (quantized) encoder, what the planner compares',fontsize=9)
for ax in axs: ax.set_xlabel('rollout step (1 step = 5 env steps)'); ax.set_ylim(0,1.4)
axs[0].set_ylabel('median squared relative error'); axs[0].legend(fontsize=8)
fig.suptitle('Open-loop prediction error, 512 dataset sequences',fontsize=9)
plt.tight_layout(); plt.savefig('results/fig_rollout_w4a4.png',dpi=170); plt.close()
print('ok')
