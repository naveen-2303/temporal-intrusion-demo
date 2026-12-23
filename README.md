# Temporal Graph-Based Network Intrusion Prediction

This small CPU demo shows how a history of directed connections becomes numeric input to a PyTorch model. It combines two excerpts from my independent research project with fictional events. The research pipeline studies next-window prediction. This demo checks feature extraction and inference mechanics only.

## Reproduce the checks

Tested on Linux with Python 3.12. From the project root run

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check.py
python -m unittest -v
~~~

On Windows with Python 3.12, create the environment with py -3.12 -m venv .venv and use .venv\\Scripts\\python.exe for the installation and test commands.

Expected output starts with

~~~text
Six synthetic feature checks passed
Three model checks passed
~~~

## Read the example

The fixture arrives out of order and includes one invalid timestamp. After sorting and filtering, the history looks like this. A dash means the endpoint has no earlier event.

| Time | Edge | Prior source flows | Prior destination flows | Prior pair flows | Seconds since source | Seconds since destination |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 s | A → X | 0 | 0 | 0 | — | — |
| 2 s | B → X | 0 | 1 | 0 | — | 2 |
| 5 s | A → X | 1 | 2 | 1 | 5 | 3 |

At five seconds A has been seen once, while X has been seen twice. The test also changes the labels and checks that all five features remain unchanged.

## Code and scope

- [features.py](features.py) wraps my AutoPipeline calculations and returns only the numeric columns.
- [model.py](model.py) contains my FeatureMLP class from the recovery evaluation notebook. It is a feed-forward network over derived features.
- [check.py](check.py) is a portfolio test harness. It fills missing intervals with zero for this example and initializes the network with a fixed seed. It checks output shape, finite values and repeatability in evaluation mode.

The synthetic fixture connects the two excerpts for illustration. The untrained scores have no predictive interpretation. This demo makes no accuracy claim. It excludes training data, checkpoints, manuscripts and research outputs. The demo preserves input order for equal timestamps. This assumes a known arrival order. If events are simultaneous and unordered, aggregate them before advancing history for a benchmark. Only time, source and destination are required. Supply one continuous history per call with consistently formatted timestamps. Missing endpoints and invalid times are dropped.

The five inputs describe individual events. The public example does not construct a future window target, perform graph message passing, train an ensemble or evaluate a forecasting benchmark. The MLP maps 5 inputs through 32 and 16 hidden units to one raw score per event. Use normal Python mode so assertions run. The additional unittest suite covers ordering, missing inputs, directionality, future events and batch shape.

Naveen is the sole author of the original research project. The synthetic test harness was added for this portfolio demo. No additional license is granted.
