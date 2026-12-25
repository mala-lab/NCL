<div align="center">
  <h2>Normality Constraint Learning: Adapting Foundation Models for Time Series Anomaly Detection</b></h2>
</div>


Official implementation of ICLR'27 paper <a href="https://arxiv.org/abs/2610.06453">"Normality Constraint Learning: Adapting Foundation Models for Time Series Anomaly Detection"</a>

## Introduction

This work proposes **<u>N</u>ormality <u>C</u>onstraint <u>L</u>earning** (**NCL**), a lightweight plug-and-play framework that can augment diverse TSFMs for accurate anomaly detection without modifying their pre-trained parameters. Our key insight is that, while TSFMs can capture a broad spectrum of temporal patterns, reconstruction/forecasting-error-based anomaly detection requires identifying and emphasizing the relevant normal patterns only; we therefore first construct a normality subspace from this broad pattern space and then adaptively steer each patch feature toward normality within the subspace, guided by compact and discriminative manifolds learned from a few normal patch features.

<p align="center">
    <img src="figures/overview.png" alt="" align="center" width="1200px" />
</p>

## Installation

Given a Python environment (this project has been fully tested under **Python 3.8**), install the dependencies using the following command:

```setup
pip install -r requirements.txt
```

## Data preparation

Sample input datasets can be found in the `dataset` folder. We have uploaded the IOPS and PSM datasets as representative subsets for running experiments. The well pre-processed datasets can be obtained from <a href="https://github.com/decisionintelligence/TAB">TAB repository</a>.


## Checkpoints preparation

We rely on the checkpoints provided by the <a href="https://github.com/decisionintelligence/TAB">TAB repository</a>, and we have uploaded the checkpoints for two representative pre-trained models (TMM and UniTS) to `ts_benchmark/baselines/pre_train/checkpoints`. Checkpoints for other models can be downloaded from their official code repositories.

## Run Experiments

- We provide experiment scripts under `./scripts/multivariate` and `./scripts/univariate`. For example, you can reproduce the experimental results as follows:

   ```shell
   #for multivariate data
   sh ./scripts/multivariate/TinyTimeMixer.sh
   sh ./scripts/multivariate/UniTS.sh
   #for univariate data
   sh ./scripts/univariate/TinyTimeMixer.sh
   sh ./scripts/univariate/UniTS.sh
   ```

## Citation

If you find this repository useful, please cite our paper:

```
@article{zhou2026normality,
  title={Normality Constraint Learning: Adapting Foundation Models for Time Series Anomaly Detection},
  author={Zhou, Xiaohui and Wang, Yijie and Xu, Hongzuo and Liang, Weixuan and Pang, Guansong},
  journal={arXiv preprint arXiv:2610.06453},
  eprint={2610.06453},
  archivePrefix={arXiv},
  year={2026}
}
```

## Acknowledgement

We appreciate the following GitHub repositories for providing valuable code bases and efforts.

- TAB [\[repo\]](https://github.com/decisionintelligence/TAB)
- CoRA [\[repo\]](https://github.com/decisionintelligence/CoRA)
- Aurora [\[repo\]](https://github.com/decisionintelligence/Aurora)
- ROSE [\[repo\]](https://github.com/decisionintelligence/ROSE)
- Time-MoE [\[repo\]](https://github.com/Time-MoE/Time-MoE)
- Chronos [\[repo\]](https://github.com/amazon-science/chronos-forecasting)
- TimesFM [\[repo\]](https://github.com/google-research/timesfm)
- TTM [\[repo\]](https://github.com/ibm-granite/granite-tsfm/tree/main/tsfm_public/models/tinytimemixer)
- MOMENT [\[repo\]](https://github.com/moment-timeseries-foundation-model/moment)
- UniTS [\[repo\]](https://github.com/mims-harvard/UniTS)
- TSPulse [\[repo\]](https://github.com/ibm-granite/granite-tsfm)
- SEMPO [\[repo\]](https://github.com/mala-lab/SEMPO)
- One-liner baeslines [\[repo\]](https://gitlab.kuleuven.be/m-group-campus-brugge/dtai_public/publications/iclr2026_timeseriesfoundationmodelsad/)
