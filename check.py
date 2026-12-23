if not __debug__:
    raise RuntimeError("Run without -O so the validation assertions execute.")

import pandas as pd
from features import features

data = pd.DataFrame({"time":["2020-01-01 00:00:05","2020-01-01 00:00:00","2020-01-01 00:00:02","invalid"],"source":["A","A","B","B"],"destination":["X","X","X","Y"],"label":[0,1,0,1],"_source_day":["demo"]*4})
out = features(data)
assert out.src_prior_flows.tolist()==[0,0,1]
assert out.dst_prior_flows.tolist()==[0,1,2]
assert out.pair_prior_flows.tolist()==[0,0,1]
assert out.seconds_since_prev_src.fillna(-1).tolist()==[-1,-1,5]
assert out.seconds_since_prev_dst.fillna(-1).tolist()==[-1,2,3]
pd.testing.assert_frame_equal(out, features(data.assign(label=0)))
print("Six synthetic feature checks passed")

# Portfolio checks only. No learned parameters or real traffic are loaded.
import torch
from model import FeatureMLP

torch.manual_seed(42)
model = FeatureMLP(out.shape[1]).eval()
inputs = torch.tensor(out.fillna(0).to_numpy(), dtype=torch.float32)
with torch.no_grad():
    first = model(inputs)
    again = model(inputs)
assert tuple(first.shape) == (3,)
assert torch.isfinite(first).all()
torch.testing.assert_close(first, again, rtol=0, atol=0)
print("Three model checks passed")
print(out.to_string(index=False))
