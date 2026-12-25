# -*- coding: utf-8 -*-
import argparse
import json
import logging
import os
import sys
import warnings
from typing import Dict, NoReturn
import pandas as pd
sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))
from ts_benchmark.common.constant import ROOT_PATH

import torch

from ts_benchmark.common.constant import CONFIG_PATH, THIRD_PARTY_PATH
from ts_benchmark.pipeline import detect
from ts_benchmark.utils.parallel import ParallelBackend


sys.path.insert(0, THIRD_PARTY_PATH)

warnings.filterwarnings("ignore")


def build_data_config(args: argparse.Namespace, config_data: Dict) -> Dict:
    """
    Builds the data loader config from commandline arguments and configuration dict
    """
    data_config = config_data["data_config"]
    data_config["data_name_list"] = args.data_name_list
    if args.data_set_name is not None:
        data_config["data_set_name"] = args.data_set_name
    return data_config


def build_model_config(args: argparse.Namespace, config_data: Dict) -> Dict:
    """
    Builds the model config from commandline arguments and configuration dict
    """
    model_config = config_data.get("model_config", None)

    if args.adapter is not None:
        args.adapter = [None if item == "None" else item for item in args.adapter]
        if len(args.model_name) > len(args.adapter):
            args.adapter.extend([None] * (len(args.model_name) - len(args.adapter)))
    else:
        args.adapter = [None] * len(args.model_name)

    if args.model_hyper_params is not None:
        args.model_hyper_params = [
            None if item == "None" else item for item in args.model_hyper_params
        ]
        if len(args.model_name) > len(args.model_hyper_params):
            args.model_hyper_params.extend(
                [None] * (len(args.model_name) - len(args.model_hyper_params))
            )
    else:
        args.model_hyper_params = [None] * len(args.model_name)

    if args.plugin_hyper_params is not None:
        args.plugin_hyper_params = [
            None if item == "None" else item for item in args.plugin_hyper_params
        ]
        if len(args.model_name) > len(args.plugin_hyper_params):
            args.plugin_hyper_params.extend(
                [None] * (len(args.model_name) - len(args.plugin_hyper_params))
            )
    else:
        args.plugin_hyper_params = [None] * len(args.model_name)

    for adapter, model_name, model_hyper_params, plugin_hyper_params in zip(
        args.adapter, args.model_name, args.model_hyper_params, args.plugin_hyper_params
    ):
        model_config["models"].append(
            {
                "adapter": adapter,
                "model_name": model_name,
                "model_hyper_params": json.loads(model_hyper_params)
                if model_hyper_params is not None
                else {},
                "plugin_hyper_params": json.loads(plugin_hyper_params)
                if plugin_hyper_params is not None
                else {},
            }
        )

    return model_config


def build_evaluation_config(args: argparse.Namespace, config_data: Dict) -> Dict:
    """
    Builds the evaluation config from commandline arguments and configuration dict
    """
    evaluation_config = config_data["evaluation_config"]

    metric_list = []
    if args.metrics != "all" and args.metrics is not None:
        for metric in args.metrics:
            metric = json.loads(metric)
            metric_list.append(metric)
        evaluation_config["metrics"] = metric_list

    default_strategy_args = evaluation_config["strategy_args"]
    strategy_args_updates = (
        json.loads(args.strategy_args) if args.strategy_args else None
    )

    if strategy_args_updates is not None:
        default_strategy_args.update(strategy_args_updates)

    if args.seed is not None:
        default_strategy_args["seed"] = args.seed

    return evaluation_config


def init_worker(env: Dict) -> NoReturn:
    """
    An initializer function for each worker that does some global setup
    """
    sys.path.insert(0, THIRD_PARTY_PATH)
    torch.set_num_threads(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="run_benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # script name
    parser.add_argument(
        "--config-path",
        type=str,
        required=True,
        help="Evaluation config file path",
    )

    parser.add_argument(
        "--data-name-list",
        type=str,
        nargs="+",
        default=None,
        help="List of series names entered by the user",
    )

    parser.add_argument(
        "--data-set-name",
        type=str,
        nargs="+",
        default=None,
        help="List of dataset name names entered by the user,"
             "only takes effect when data_name_list is not specified",
    )

    # model_config
    parser.add_argument(
        "--adapter",
        type=str,
        nargs="+",
        default=None,
        help="Adapter used to adapt the method to our pipeline",
    )

    parser.add_argument(
        "--model-name",
        type=str,
        nargs="+",
        required=True,
        help="The relative path of the model that needs to be evaluated",
    )
    parser.add_argument(
        "--model-hyper-params",
        type=str,
        nargs="+",
        default=None,
        help=(
            "The input parameters corresponding to the models to be evaluated "
            "should correspond one-to-one with the --model-name options."
        ),
    )

    # evaluation_config
    parser.add_argument(
        "--metrics",
        type=str,
        nargs="+",
        default=None,
        help="Evaluation metrics that need to be calculated",
    )
    parser.add_argument(
        "--strategy-args",
        type=str,
        default=None,
        help="Parameters required for evaluating strategies",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed that is set before evaluating any model-series pair, "
             "by default, use the seed value in the config file"
    )

    # evaluation engine
    parser.add_argument(
        "--eval-backend",
        type=str,
        default="sequential",
        choices=["sequential", "ray"],
        help="Evaluation backend, use ray for parallel evaluation",
    )
    parser.add_argument(
        "--num-cpus",
        type=int,
        default=os.cpu_count(),
        help="Number of cpus to use, only available in both backends",
    )
    parser.add_argument(
        "--gpus",
        type=int,
        nargs="+",
        default=None,
        help="List of gpu devices to use, only available in ray backends",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=os.cpu_count(),
        help="Number of evaluation workers",
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=600,
        help="Time limit for each evaluation task, in seconds",
    )
    parser.add_argument(
        "--max-tasks-per-child",
        type=int,
        default=100,
        help="Max tasks to run on a single worker when using parallel backends",
    )

    parser.add_argument('--data_name', type=str,
                        default='IOPS',
                        help='dataset name')
                        # choices=['IOPS', 'KDD21', 'NAB', 'NASA-MSL-new', 'NASA-SMAP-new', 'PSM', 'M_SMD', 'SWAT', 'PUMP', 'NYC'])

    parser.add_argument(
        "--plugin-hyper-params",
        type=str,
        nargs="+",
        default='',
        help=(
            "The input parameters corresponding to the models to be evaluated "
            "should correspond one-to-one with the --model-name options."
        ),
    )
    parser.add_argument('--runs', help='', type=int, default=3)


    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s(%(lineno)d): %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    torch.set_num_threads(3)
    with open(os.path.join(CONFIG_PATH, args.config_path), "r") as file:
        config_data = json.load(file)

    required_configs = [
        "data_config",
        "model_config",
        "evaluation_config"
    ]
    for config_name in required_configs:
        if config_data.get(config_name) is None:
            raise ValueError(f"{config_name} is none")

    data_config = build_data_config(args, config_data)
    model_config = build_model_config(args, config_data)
    evaluation_config = build_evaluation_config(args, config_data)

    ParallelBackend().init(
        backend=args.eval_backend,
        n_workers=args.num_workers,
        n_cpus=args.num_cpus,
        gpu_devices=args.gpus,
        default_timeout=args.timeout,
        max_tasks_per_child=args.max_tasks_per_child,
        worker_initializers=[init_worker],
    )
    filter_name = args.data_name.split(',')
    del_cols = ['file_name']
    all_results = pd.DataFrame()

    seq_len = model_config.get('models', [{}])[0].get('model_hyper_params', {}).get('seq_len')
    horizon = model_config.get('models', [{}])[0].get('model_hyper_params', {}).get('horizon')

    for i in range(args.runs):
        evaluation_config['strategy_args']['seed'] = evaluation_config['strategy_args']['seed'] + i
        try:
            results = detect(
                data_config,
                model_config,
                evaluation_config,
                filter_name=filter_name,
            )
            cols_to_convert = results.columns.drop(del_cols[0])
            results[cols_to_convert] = results[cols_to_convert].apply(pd.to_numeric, errors='coerce')
            avg_row = results[cols_to_convert].mean()

            new_row = pd.DataFrame([avg_row])
            new_row[del_cols[0]] = filter_name[0]
            new_row['runs'] = f'{i + 1}/{args.runs}'
            new_row = new_row.reindex(columns=list(results.columns) + ['runs'])
            all_results = pd.concat([all_results, new_row], ignore_index=True)
        except Exception as e:
            print(f"Run {i + 1}/{args.runs} failed: {e}")
            continue

    ParallelBackend().close(force=True)
    if all_results.empty:
        print("All runs failed.")
    else:
        exclude_cols = [del_cols[0], 'runs']
        final_cols = [c for c in all_results.columns if c not in exclude_cols]
        all_results[final_cols] = all_results[final_cols].apply(pd.to_numeric, errors='coerce')

        final_avg_row = pd.DataFrame([all_results[final_cols].mean()])
        final_avg_row[del_cols[0]] = filter_name[0]
        final_avg_row['runs'] = f'avg/{args.runs}'

        final_std_row = pd.DataFrame([all_results[final_cols].std()])
        final_std_row[del_cols[0]] = filter_name[0]
        final_std_row['runs'] = f'std/{args.runs}'
        print(all_results)
        print(final_avg_row)