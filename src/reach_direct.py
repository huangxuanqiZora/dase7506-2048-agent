"""Fine-tune the released Qwen board policy on search action preferences for single-step play."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.benchmark_policy import evaluate
from src.distill_policy import DistilledPolicy
from src.export_policy import BoardMoves
from src.training_io import file_sha256


class DirectPolicy(DistilledPolicy):
    def __init__(self, config):
        super().__init__(config)
        # The original Qwen and input projection remain active. An initially zero
        # residual adds line geometry of predicted boards in the move's frame.
        self.geometry = nn.Sequential(nn.Linear(113, 192), nn.GELU(),
                                      nn.Linear(192, config["hidden_size"]))
        nn.init.zeros_(self.geometry[-1].weight)
        nn.init.zeros_(self.geometry[-1].bias)
        self.register_buffer("line_place", 16 ** torch.arange(4))
        raw = np.indices((16,) * 4).reshape(4,-1).T[:, ::-1].copy()
        # Index 0 is the low nibble: tile levels are encoded left to right.
        delta = np.diff(raw**4, axis=1)
        up, down = delta.clip(min=0).sum(1), (-delta).clip(min=0).sum(1)
        compact = np.take_along_axis(raw, np.argsort(raw == 0, axis=1, stable=True), axis=1)
        same = (compact[:,1:] == compact[:,:-1]) & (compact[:,1:] != 0)
        starts = same & ~np.pad(same[:,:-1], ((0,0),(1,0)))
        monotone = np.minimum(up, down)
        pairs = same.sum(1) + starts.sum(1)
        vacancy = (raw == 0).sum(1)
        penalty = (raw**3.5).sum(1)
        line_score = vacancy*270 + pairs*700 - 47*monotone - 11*penalty
        desc = np.column_stack((raw/10, np.log1p(up)/8, np.log1p(down)/8,
                                np.log1p(monotone)/8, pairs/3, vacancy/4, penalty/3500,
                                ((raw[:,1:] == raw[:,:-1]) & (raw[:,1:] != 0)).sum(1)/3,
                                np.abs(np.diff(raw,axis=1)).sum(1)/24, line_score/100000))
        self.register_buffer("line_stats", torch.tensor(desc, dtype=torch.float32))

    def features(self, levels, masks):
        raw = self.dynamics(levels)
        denom = masks.sum(1)[:, None,None].clamp_min(1)
        centered = raw - (raw*masks.unsqueeze(-1)).sum(1,keepdim=True)/denom
        slack = raw[...,0].masked_fill(~masks, -1e9).amax(1,keepdim=True)-raw[...,0]
        old = torch.cat((slack.clamp_min(0).log1p().unsqueeze(-1),centered[...,1:]/8),-1)
        after = self.dynamics.afterstates(levels).long()
        idx = self.rotations.flatten(1).unsqueeze(0).expand(after.size(0),-1,-1)
        oriented = after.flatten(-2).gather(-1,idx).reshape(-1,4,4,4)
        lines = torch.cat((oriented,oriented.transpose(-1,-2)),dim=-2)
        desc = self.line_stats[(lines*self.line_place).sum(-1)]
        q = desc[..., -1].sum(-1)
        # Distill differences across candidate moves. This scalar is also
        # available as a sum of the eight line descriptors above.
        relative = (q.masked_fill(~masks, -1e8).amax(1,keepdim=True)-q).clamp_min(0)
        gap = (relative*100).log1p().unsqueeze(-1)
        return old, torch.cat((desc.flatten(-2), centered/8, raw[...,0:1].clamp_min(0).log1p(), gap), dim=-1)

    def scores(self, old, features, masks):
        h = self.project(old) + self.geometry(features)
        cos = self.rotary_cos.to(h.dtype)
        h = self.block(h, position_embeddings=(cos, torch.zeros_like(cos)))
        return self.readout(self.norm(h)).squeeze(-1).float().masked_fill(~masks,-1e9)

    def forward(self, levels, masks):
        return self.scores(*self.features(levels,masks), masks)


def export(checkpoint, destination):
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = DirectPolicy(weights["config"])
    model.load_state_dict(weights["weights"])
    wrapper = BoardMoves(model).eval()
    boards = torch.tensor([[[2,0,2,4],[0,0,0,0],[2,0,0,0],[0,0,0,0]]])
    masks = torch.ones(1,4,dtype=torch.bool)
    with torch.inference_mode():
        traced = torch.jit.freeze(torch.jit.trace(wrapper,(boards,masks),check_trace=False))
        boards = boards.repeat(3,1,1)
        masks = torch.tensor([[False,False,False,False],[True,False,False,True],[False,False,True,False]])
        torch.testing.assert_close(traced(boards,masks),wrapper(boards,masks))
        metadata = dict(source_sha256=file_sha256(checkpoint),depth=1,actions=["UP","RIGHT","DOWN","LEFT"])
        with destination.open("xb") as stream:
            torch.jit.save(traced,stream,_extra_files={"policy.json":json.dumps(metadata)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,default=Path("experiments/distill_afterstate/best.pt"))
    p.add_argument("--data",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--records",type=int,default=220000)
    p.add_argument("--updates",type=int,default=180)
    p.add_argument("--lr",type=float,default=0.00015)
    p.add_argument("--batch",type=int,default=256)
    p.add_argument("--dev-games",type=int,default=32)
    p.add_argument("--resume",type=Path)
    p.add_argument("--mirror",action="store_true",help="Mirror half of the training boards and their direction labels")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(19)
    torch.set_num_threads(3)
    parent=torch.load(args.parent,map_location="cpu",weights_only=True)
    model=DirectPolicy(parent["config"])
    keys=model.load_state_dict(parent["weights"],strict=False)
    assert not keys.unexpected_keys and set(keys.missing_keys)=={"line_stats","line_place",*("geometry."+k for k in model.geometry.state_dict())}
    if args.resume:
        model.load_state_dict(torch.load(args.resume,map_location="cpu",weights_only=True)["weights"])
    model.cuda()
    data={k:[] for k in ("levels","masks","targets")}
    rng=np.random.default_rng(19)
    for path in args.data:
        with np.load(path) as d:
            n=len(d["levels"])
            ids=rng.choice(n,size=min(n,args.records//len(args.data)),replace=False)
            for k in data:
                data[k].append(d[k][ids])
    levels, masks, targets=[torch.tensor(np.concatenate(v),device="cuda") for v in data.values()]
    masks=masks.bool()
    targets=targets.float()
    if args.mirror:
        take=torch.rand(len(levels),device="cuda")<0.5
        levels[take]=levels[take].flip(-1)
        masks[take]=masks[take][:,[0,3,2,1]]
        targets[take]=targets[take][:,[0,3,2,1]]
    with torch.no_grad():
        feature_batches=[model.features(levels[i:i+1024],masks[i:i+1024]) for i in range(0,len(levels),1024)]
        old,features=[torch.cat(items).half() for items in zip(*feature_batches)]
        del feature_batches
    opt=torch.optim.AdamW([{"params":list(model.geometry.parameters()),"lr":args.lr*3},
                           {"params":[p for n,p in model.named_parameters() if not n.startswith("geometry.")]}],
                          lr=args.lr,weight_decay=0.002,fused=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=args.lr/5)
    best=(-1,-1)
    history=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        for _ in range(args.updates):
            ids=torch.randint(len(masks),(args.batch,),device="cuda")
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred=model.scores(old[ids].float(),features[ids].float(),masks[ids])
                loss=-(pred.log_softmax(-1)*targets[ids]).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        scheduler.step()
        model.eval()
        # Deployed precision and benchmark precision match.
        @torch.inference_mode()
        def choose(b,m):
            levels=torch.as_tensor(np.log2(np.maximum(1,b)),device="cuda").long()
            return model(levels,torch.as_tensor(m,device="cuda")).argmax(-1).cpu().numpy()
        games=evaluate(choose,range(76000,76000+args.dev_games),2000,args.dev_games)
        stats=games["summary"]
        metric=(stats["reach_2048_rate"],stats["mean_score"])
        history.append({"epoch":epoch,**stats})
        if metric>best:
            best=metric
            torch.save({"config":parent["config"],"weights":model.state_dict()},args.out/"best.pt")
            (args.out/"dev_games.json").write_text(json.dumps(games))
        print(history[-1],flush=True)
    meta=dict(parent_sha256=file_sha256(args.parent),args=vars(args),history=history,
              dataset_sha256={str(p):file_sha256(p) for p in args.data},gpu=torch.cuda.get_device_name())
    (args.out/"training.json").write_text(json.dumps(meta,default=str,indent=2))
    export(args.out/"best.pt",args.out/"policy.pt")


if __name__=="__main__":
    main()

