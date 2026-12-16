"""Rename old HF ViT key names in a checkpoint to transformers 5.x names (11/22 blocker #2)."""
import re, sys, torch
src, dst = sys.argv[1], sys.argv[2]
sd = torch.load(src, map_location='cpu', weights_only=False)
out = {}
for k, v in sd.items():
    n = k
    n = n.replace('encoder.encoder.layer.', 'encoder.layers.')
    n = n.replace('.attention.attention.query.', '.attention.q_proj.')
    n = n.replace('.attention.attention.key.', '.attention.k_proj.')
    n = n.replace('.attention.attention.value.', '.attention.v_proj.')
    n = n.replace('.attention.output.dense.', '.attention.o_proj.')
    n = n.replace('.intermediate.dense.', '.mlp.fc1.')
    n = re.sub(r'(encoder\.layers\.\d+)\.output\.dense\.', r'\1.mlp.fc2.', n)
    out[n] = v
torch.save(out, dst)
print('renamed', sum(a != b for a, b in zip(sd, out)), 'of', len(sd))
