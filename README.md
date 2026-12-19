# BSPHawkes

**Backward Shrinking Processes: A Hawkes Cascade Framework for Fault Localisation in Industrial Control Systems.**

Adewumi Ojuolape and Shanfeng Hu, Northumbria University. Accepted at KDD 2027\.

Given the alarms raised during an incident, BSP ranks the process variables by how likely each is to be the fault origin, then shrinks the candidate set to a small credible set of origins.

## Method

1. **Onset Rarity Score (ORS).** From fault-free operation, estimate how likely each variable is to alarm spontaneously by a given time. A variable that is normally quiet but alarms early in an incident is strong evidence of an origin: `s_j = -log P_ff(T_j <= t_j)`.

2. **Origin likelihood.** For each candidate origin `j`, compare "j started a Hawkes cascade through the plant graph" with "all alarms are spontaneous":

```
score(j) = w * s_j + sum over later alarms i reachable from j of log(1 + q * rho^d(j,i) / p_i)
```

   where `d(j,i)` is the directed hop distance, `rho` the per-hop branching ratio and `q` the trigger strength.

3. **Backward shrinking.** Scores become a posterior `P(j) ∝ exp(score_j / tau)`; the credible origin set is the smallest top-ranked set holding the target posterior mass. `tau` is calibrated on development faults.

**Ablations:** ORS (rarity only), OOR (Ordered Onset Rarity: rarity minus the rarity of all earlier alarms), and the explained-fraction variant (Table 2 of the paper). **Baselines:** first alarm, Granger causality with PageRank, transfer-entropy net flow. **LLM-augmented BSP:** an LLM's downstream confidence is combined with BSP by re-ranking the credible set, pre-filtering candidates (with or without plant documents), or a posterior agreement score.

## Repository

```
bsphawkes/
  alarms.py         alarm onset extraction
  onset_rarity.py   fault-free onset model: ORS and OOR
  graph.py          hop distances and control graphs (reversed, degree-preserving, random)
  bsp.py            origin likelihood, posterior, credible sets, temperature calibration
  baselines.py      first alarm, Granger-PageRank, transfer-entropy net flow
  metrics.py        tie-fair HR@k / MRR, bootstrap intervals, paired Wilcoxon tests
  llm.py            LLM scoring with on-disk cache and BSP combination rules
  figures.py        publication figures
  tep.py            Tennessee Eastman variables, CIPCaD-Bench graph, fault labels, loaders
  swat.py           SWaT variables, documented plant graph, attack labels, local baselines
legacy/             explained-fraction variant compared in Table 2 (not used by bsphawkes)
tep.ipynb           Tennessee Eastman experiment (design selection and test)
swat.ipynb          SWaT transfer test with the design frozen on Tennessee Eastman
```

## Data

Tennessee Eastman simulation data of Rieth et al. (2017), Harvard Dataverse, doi:10.7910/DVN/6C3JR1. Export the training files to CSV and place them as:

```
TEP/TEP_FaultFree_Training.csv
TEP/TEP_Faulty_Training.csv
```

Plant graph: CIPCaD-Bench (Menegozzo et al., 2022). Fault origins: Ou et al. (2026), J. Process Control 160:103674.

SWaT (December 2015 release, iTrust, SUTD; available on request from iTrust, not redistributed here):

```
swat/normal.xlsx
swat/attack.xlsx
```

SWaT plant graph: PLC control reactions (Adepu and Mathur, 2016\) and stage flow (Mathur and Tippenhauer, 2016). Attack targets: Goh et al. (2016), as tabulated by Shalyga et al. (2018).

## Running

```sh
pip install -r requirements.txt
jupyter notebook tep.ipynb
```

In Google Colab, place the repository in `MyDrive/BSPHawkes`; the first cell mounts Drive and sets the path. Run `tep.ipynb` first; `swat.ipynb` uses the design it selects. Results and figures are written to `results/tep/` and `results/swat/`.

**Protocol.** Each run is localised from its own alarms. All design choices (estimator, `rho`, `q`, graph mode, `w`, `tau`) are selected on development faults 5, 7, 10, 11, 12, 14\. The frozen design is evaluated once on test faults 1, 2, 4, 6, 8, 13\. Ties in every ranking are broken uniformly at random (expected metrics).

**LLM section.** Copy `.env.example` to `.env`, add your API key, and set `RUN_LLM = True` in section 8\. Responses are cached in `results/tep/llm_cache/`, so reruns are free and reproducible. Never commit `.env`.

## Results

**Tennessee Eastman, test faults, 300 runs**

| Method | HR@1 | HR@3 | MRR |
| :---- | :---- | :---- | :---- |
| **BSP** | **0.227** | **0.430** | **0.366** |
| ORS (exp) | 0.217 | 0.340 | 0.320 |
| OOR (exp) | 0.167 | 0.247 | 0.268 |
| First alarm | 0.079 | 0.228 | 0.216 |
| Granger-PR | 0.130 | 0.180 | 0.215 |
| TE-net | 0.028 | 0.180 | 0.165 |
| Explained-fraction variant | 0.016 | 0.063 | 0.112 |

90% credible origin sets keep 3.1 of 43.2 alarming candidates on average (92.5% reduction). Coverage on the test faults is 0.45 against a nominal 0.90; calibration across fault types is open work.

**SWaT transfer test.** With every setting frozen on Tennessee Eastman, BSP reaches MRR 0.315 against 0.332 for first alarm. With the alarm window chosen by cross-validation on SWaT, BSP reaches 0.379 against 0.274 for the best baseline (TE-net) and 0.251 for first alarm.

## Citation

```bibtex
@inproceedings{ojuolape2027bsp,
  author    = {Ojuolape, Adewumi and Hu, Shanfeng},
  title     = {Backward Shrinking Processes: A Hawkes Cascade Framework for Fault Localisation in Industrial Control Systems},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '27)},
  year      = {2027},
  address   = {San Jose, CA, USA},
  publisher = {ACM},
  doi       = {10.1145/3862868.3871140}
}
```

&nbsp;

## Licence

Code released under the MIT Licence (see `LICENSE`). The TEP and SWaT datasets are subject to their own terms.