"""Gather true-environment trajectories and action scores for direct-policy distillation."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from src import game
from src.distill_teacher import label
from src.reach_search import ReachSearch
from src.training_io import file_sha256
from tile_rl import TileEnv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows",type=Path,required=True)
    parser.add_argument("--start",type=int,default=72500)
    parser.add_argument("--games",type=int,default=160)
    parser.add_argument("--depth",type=int,default=3)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--student",type=Path,help="Use this student's own visited positions for teacher labeling")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    seeds=range(args.start,args.start+args.games)
    if args.student:
        from src.benchmark_policy import deployed_policy
        student,_=deployed_policy(args.student,"cuda")
    boards, scores, episode_ids, outcomes=[],[],[],{}
    with ReachSearch(args.rows,depth=args.depth,threads=args.threads) as teacher, ExitStack() as stack:
        envs=[stack.enter_context(TileEnv(max_steps=2000)) for _ in seeds]
        active={s:env.reset(seed=s) for s,env in zip(seeds,envs)}
        while active:
            ids=list(active)
            values=np.stack([active[s][0] for s in ids])
            levels=game.values_to_levels(values)
            actions=teacher.score_levels(levels)
            masks=np.stack([active[s][1]["action_mask"] for s in ids])
            if not np.array_equal(masks,np.isfinite(actions)):
                raise RuntimeError("Teacher and environment disagree about legal directions")
            boards.append(levels)
            scores.append(actions.astype(np.float32))
            episode_ids.append(ids)
            selected=student(values,masks.astype(bool)) if args.student else actions.argmax(1)
            for seed,a in zip(ids,selected):
                b,_,over,cap,info=envs[seed-seeds[0]].step(int(a))
                if over or cap or info["reached_2048"]:
                    outcomes[seed]=dict(win=bool(info["reached_2048"]),steps=info["steps"],score=info["score"])
                    del active[seed]
                else:
                    active[seed]=(b,info)
    ids=np.concatenate(episode_ids)
    data=label(np.concatenate(boards),scores=np.concatenate(scores),temperature=400.)
    with (args.out/"train.npz").open("xb") as f:
        np.savez_compressed(f,**data,episode_seeds=ids)
    meta=dict(args=vars(args),row_sha256=file_sha256(args.rows),games=outcomes,
              reached=sum(g["win"] for g in outcomes.values()),total=len(outcomes),boards=len(ids))
    (args.out/"collection.json").write_text(json.dumps(meta,default=str,indent=2))
    print("Generated", len(ids),"boards;",meta["reached"],"reached 2048 of",meta["total"],flush=True)


if __name__=="__main__":
    main()

