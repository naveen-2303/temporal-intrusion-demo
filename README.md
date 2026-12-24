# Temporal graph intrusion forecasting

An offline next-window experiment. The runnable public path uses fictional endpoint IDs, synthetic traffic and a seeded generator. No network access or private data is needed after installation. The research and historical model files remain separate.

## Quick start

Use a new Python 3.12 environment from the repository root.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-forecast.txt
python -m forecast --out runs/demo
python -m unittest discover -s tests -v
~~~

On Windows use .venv\\Scripts\\activate. Choose a fresh output directory for each run. For a notebook, extract the project in a fresh Colab runtime, change to its root and run notebooks/Run.ipynb. Alternatively upload Temporal-source.zip to /content before running the notebook. Only extract a trusted archive. Restart the runtime if pip replaces already imported packages.

The separate PyTorch example below has additional dependencies. Install requirements.txt as well before running check.py or full unittest discovery.

## From flows to a prediction

1. At the end of a five-minute interval, count flows, distinct senders, recipients and protocols. Collapse ordered endpoint pairs into weighted directed edges. No endpoint IDs enter the estimator.
2. Calculate 14 graph summaries. Degrees count distinct neighbors. Means use active senders or recipients. High degree starts at 10. Reciprocal fraction excludes self-loops. The ten absolute and ten relative changes use only the previous adjacent window on the same day. Missing history or a zero relative denominator gives zero.
3. Predict whether any non-BENIGN flow occurs in the following five minutes. Drop examples spanning a gap or midnight. Never use next-window measurements or label columns as predictors. The final window may provide a target without being a training example.
4. Fit scaled logistic regression and random forests on earlier dates only. Compare traffic, traffic plus graph, traffic plus changes, and all features. Choose a threshold on validation by F1, MCC, precision, then higher threshold. Rank by validation AP, F1 and MCC. Also compare a soft vote of the best member from each family. Evaluate the selected candidate and diagnostic alternatives on later dates. Never use the latter to retune.
5. Read report.json for splits, config, fingerprint, validation and test metrics. predictions.csv contains test probabilities. alignment.csv links feature times to targets. Keep all outputs private for real data. The always-positive and training-prevalence baselines contextualize class imbalance. Undefined ranking metrics on a one-class test set are null. Synthetic scores are software checks only.

## Bring your own authorized data

Copy configs/demo.json outside the repository. Set source to flows, policy to A (Label) or B (Original Label), and the three inclusive calendar cutoffs in increasing order. Supply a pre-cleaned CSV with Timestamp, Src IP, Dst IP, Protocol and the selected label. Use consistent, timezone-naive ISO timestamps in one local clock. The loader treats each row as a flow and assumes it is available by window close. Resolve duplicate records, asynchronous arrivals and label semantics upstream. This in-memory loader is intended for bounded data. It does not deduplicate or infer missing labels.

~~~sh
python -m forecast --config /path/to/config.json --input /path/to/flows.csv --out runs/local
~~~

For an audited feature table choose source windows. Provide window_start, next_window_start, target_next_window, policy and the numeric columns listed by forecast.prepare.GROUPS["combined"]. The loader checks structural constraints. Verify upstream feature timing and target lineage independently. Input tables are trusted research artifacts. This pipeline does not implement packet capture, online enforcement, GNN training or a reproduction of every historical experiment.

## Legacy event-level smoke test

The original small CPU demo shows how a history of directed connections becomes numeric input to a PyTorch model. It combines two excerpts from my independent research project with fictional events. The research pipeline studies next-window prediction. This demo checks feature extraction and inference mechanics only.

## Reproduce the checks

Tested on Linux with Python 3.12. From the project root run

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check.py
python -m unittest test_demo -v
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
