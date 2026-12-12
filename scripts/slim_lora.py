"""Convert full conv-LoRA checkpoints (format mindset/1 with the ~94M frozen anatomix-dev backbone weights) into slim
checkpoints (save_model slim=True: LoRA adapters, heads, lambdas + a SHA-256 of the frozen weights), and verify:
  1. every tensor of the reloaded slim model equals the full checkpoint (bit-identical);
  2. optionally (--check_pair), one AbdomenCTCT registration gives the same field with both.
usage: python scripts/slim_lora.py FULL.pth SLIM.pth [--check_pair]   (CPU is enough)"""
import argparse, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mindset.registration import Config
from mindset.registration.pipeline import load_model, save_model, frozen_keys

ap = argparse.ArgumentParser()
ap.add_argument('full'); ap.add_argument('slim'); ap.add_argument('--check_pair', action='store_true')
a = ap.parse_args()
ck = torch.load(a.full, map_location='cpu', weights_only=False)
net, cfg = load_model(a.full, 'cpu')
assert frozen_keys(net), 'no frozen conv-LoRA backbone in this checkpoint'
save_model(a.slim, net, cfg, meta=dict(ck.get('meta', {}), slimmed_from=os.path.abspath(a.full)))
net2, cfg2 = load_model(a.slim, 'cpu')
s1, s2 = net.state_dict(), net2.state_dict()
assert s1.keys() == s2.keys() and all(torch.equal(s1[k], s2[k]) for k in s1), 'reloaded weights differ'
assert cfg2.levels == cfg.levels
print(f'{a.slim}: {os.path.getsize(a.slim) / 1e6:.1f} MB (full {os.path.getsize(a.full) / 1e6:.0f} MB), '
      f'{len(s1)} tensors bit-identical, levels {cfg2.levels}')
if a.check_pair:
    from mindset.data import abdomenctct as abd
    from mindset.registration import register
    Cf, Cm = abd.load_case(21), abd.load_case(22)
    cfg.solver = cfg2.solver = 'cg'; cfg.pdd = cfg2.pdd = False
    u1 = register(net, cfg, Cf['img'], Cm['img'], abd.SPACING, 'cpu', ic=0)
    u2 = register(net2, cfg2, Cf['img'], Cm['img'], abd.SPACING, 'cpu', ic=0)
    print('registration 21<-22 (forward, CPU): max |u_full - u_slim| =', float((u1 - u2).abs().max()))
