"""Independent NumPy action-chunk BC baseline for OCBench NPZ shards.
Not the report's HT policy or Clean expert. Uses MSE and offline validation.
"""
import argparse
from pathlib import Path
import numpy as np
from audit import episode_bounds


class Shard:
    def __init__(self, path, horizon, success_reward, gripper_index, threshold, max_switches):
        with np.load(path, allow_pickle=False) as f:
            self.obs = np.asarray(f["observations"], dtype=np.float32)
            self.act = np.asarray(f["actions"], dtype=np.float32)
            rewards = np.asarray(f["rewards"]).reshape(-1)
            episodes = episode_bounds(f["terminals"], len(self.act))
        if self.obs.ndim != 2 or self.act.ndim != 2 or len(rewards) != len(self.act):
            raise ValueError("expected aligned state/action/reward arrays")
        extra = len(self.obs) - len(self.act)
        if extra not in (0, len(episodes)):
            raise ValueError("unsupported observation layout")
        offset = int(extra != 0)
        self.horizon = horizon
        self.action_starts, self.obs_starts, self.counts = [], [], []
        for i, (a,b) in enumerate(episodes):
            if not np.any(rewards[a:b] >= success_reward):
                continue
            if max_switches is not None:
                grip = self.act[a:b, gripper_index] >= threshold
                if np.count_nonzero(grip[1:] != grip[:-1]) > max_switches:
                    continue
            count = b-a-horizon+1
            if count > 0:
                self.action_starts.append(a)
                self.obs_starts.append(a+i*offset)
                self.counts.append(count)
        if not self.counts:
            raise ValueError("no eligible full action chunks")
        self.action_starts = np.asarray(self.action_starts)
        self.obs_starts = np.asarray(self.obs_starts)
        self.ends = np.cumsum(self.counts)

    def sample(self, rng, batch):
        selected = rng.integers(self.ends[-1], size=batch)
        ep = np.searchsorted(self.ends, selected, side="right")
        previous = np.r_[0, self.ends[:-1]][ep]
        delta = selected-previous
        x = self.obs[self.obs_starts[ep]+delta]
        a = self.action_starts[ep]+delta
        y = self.act[a[:,None]+np.arange(self.horizon)[None,:]]
        return x, y.reshape(batch, -1)


class MLP:
    def __init__(self, dimensions, rng):
        self.w = [rng.standard_normal((a,b)).astype(np.float32)*np.sqrt(2/a)
                  for a,b in zip(dimensions[:-1],dimensions[1:])]
        self.b = [np.zeros(w.shape[1], dtype=np.float32) for w in self.w]
        self.params = self.w+self.b
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x):
        h = [x]
        for i,(w,b) in enumerate(zip(self.w,self.b)):
            z = h[-1]@w+b
            h.append(np.maximum(z,0) if i<len(self.w)-1 else z)
        return h

    def update(self, x, y, lr):
        h=self.forward(x)
        error=h[-1]-y
        grad=2*error/error.size
        gw,gb=[],[]
        for i in range(len(self.w)-1,-1,-1):
            gw.append(h[i].T@grad)
            gb.append(grad.sum(axis=0))
            if i:
                grad=(grad@self.w[i].T)*(h[i]>0)
        self.t+=1
        for p,m,v,g in zip(self.params,self.m,self.v,gw[::-1]+gb[::-1]):
            m*=.9; m+=.1*g
            v*=.999; v+=.001*g*g
            p-=lr*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8)
        return float(np.mean(error**2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path); p.add_argument("val",type=Path)
    p.add_argument("--width",type=int,default=128); p.add_argument("--depth",type=int,default=2)
    p.add_argument("--horizon",type=int,default=25); p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--batch",type=int,default=64); p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--seed",type=int,default=41)
    p.add_argument("--success-reward",type=float,required=True)
    p.add_argument("--gripper-index",type=int,required=True)
    p.add_argument("--threshold",type=float,required=True)
    p.add_argument("--max-switches",type=int)
    a=p.parse_args()
    if min(a.width,a.depth,a.horizon,a.steps,a.batch)<=0: p.error("positive training dimensions required")
    if a.train.resolve()==a.val.resolve(): p.error("use distinct training and validation shards")
    args=(a.horizon,a.success_reward,a.gripper_index,a.threshold)
    train=Shard(a.train,*args,a.max_switches)
    val=Shard(a.val,*args,None)
    rng=np.random.default_rng(a.seed)
    x,y=train.sample(rng,4096)
    xm,xs=x.mean(0),np.maximum(x.std(0),1e-5)
    ym,ys=y.mean(0),np.maximum(y.std(0),1e-5)
    vx,vy=val.sample(np.random.default_rng(12345),1024)
    model=MLP([x.shape[1]]+[a.width]*a.depth+[y.shape[1]],rng)
    print("step,train_normalized_mse,validation_action_mse")
    for step in range(1,a.steps+1):
        x,y=train.sample(rng,a.batch)
        loss=model.update((x-xm)/xs,(y-ym)/ys,a.lr)
        if step==1 or step%100==0 or step==a.steps:
            pred=model.forward((vx-xm)/xs)[-1]*ys+ym
            print(f"{step},{loss:.8f},{np.mean((pred-vy)**2):.8f}",flush=True)


if __name__=="__main__":
    main()
