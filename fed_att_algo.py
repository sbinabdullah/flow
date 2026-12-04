# -*- coding: utf-8 -*-
"""
-----------------------------------------------
# File: fed_att_algo.py
# This file is created by Chuanting Zhang
# Email: chuanting.zhang@kaust.edu.sa
# Date: 2020-01-20 (YYYY-MM-DD)
-----------------------------------------------
"""
import numpy as np
import h5py
import tqdm
import copy
import torch
import pandas as pd
import random
from collections import defaultdict
import os
import sys
import time

from utils.misc import args_parser, average_weights_att, get_device
from utils.misc import get_data, process_isolated
from utils.models import LSTM
from utils.fed_update import LocalUpdate, test_inference
from utils.metrics import CommTracker, evaluate_predictions, model_num_params, save_run_result

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if __name__ == '__main__':
    start_time = time.time()
    args = args_parser()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.directory, exist_ok=True)

    data, df_ori, selected_cells, mean, std, lng, lat = get_data(args)
    device = get_device(args)
    # print(selected_cells)

    parameter_list = 'FedAtt-Data-{:}-type-{:}-'.format(args.file, args.type)
    parameter_list += 'rho-{:.3f}-cluster-{:}-lr-{:.4f}-'.format(args.rho, args.cluster, args.lr)
    parameter_list += '-frac-{:.2f}-le-{:}-lb-{:}-epsilon-{:.2f}-seed-{:}'.format(args.frac, args.local_epoch,
                                                                                  args.local_bs, args.epsilon,
                                                                                  args.seed)
    log_id = args.directory + parameter_list
    # print(args)

    train, val, test = process_isolated(args, data)

    global_model = LSTM(args).to(device)
    global_weights = global_model.state_dict()
    n_params = model_num_params(global_model)
    comm = CommTracker()
    # training
    best_val_loss = None
    val_loss = []
    val_acc = []
    cell_loss = []
    loss_hist = []
    round_losses = []
    for epoch in tqdm.tqdm(range(args.epochs)):
        local_weights, local_losses = [], []
        # print(f'\n Global Training Round: {epoch+1}|\n')

        m = max(int(args.frac * args.bs), 1)
        cell_idx = random.sample(selected_cells, m)
        comm.record_downlink(n_params, num_clients=m)
        # print(cell_idx)

        for cell in cell_idx:
            cell_train, cell_test = train[cell], test[cell]
            local_model = LocalUpdate(args, cell_train, cell_test)
            w, loss, epoch_loss = local_model.update_weights(model=copy.deepcopy(global_model),
                                                             global_round=epoch)
            local_weights.append(copy.deepcopy(w))
            local_losses.append(copy.deepcopy(loss))
            cell_loss.append(loss)

        comm.record_dense_upload(n_params, num_clients=m)
        comm.end_round()
        loss_hist.append(sum(cell_loss)/len(cell_loss))
        round_losses.append(float(sum(local_losses) / len(local_losses)))

        # Update global model
        global_weights = average_weights_att(local_weights, global_weights, args.epsilon)
        global_model.load_state_dict(global_weights)

    # test
    pred, truth = defaultdict(), defaultdict()
    test_loss_list = []
    test_mse_list = []
    nrmse = 0.0
    global_model.load_state_dict(global_weights)
    with torch.no_grad():
        for cell in selected_cells:
            cell_test = test[cell]

            test_loss, test_mse, test_nrmse, pred[cell], truth[cell] = test_inference(args, global_model, cell_test)
            # print(f'Cell: {cell} MSE: {test_mse:.4f}')
            nrmse += test_nrmse

            test_loss_list.append(test_loss)
            test_mse_list.append(test_mse)

    nrmse = nrmse / len(selected_cells)
    eval_metrics = evaluate_predictions(pred, truth, nrmse=nrmse)
    comm_summary = comm.summary()
    runtime_sec = time.time() - start_time

    if args.result_json:
        save_run_result(
            path=args.result_json,
            algorithm='FedAtt',
            args=args,
            device=device,
            metrics_dict=eval_metrics,
            comm_summary=comm_summary,
            history={
                'round_loss': round_losses,
                'comm_rounds': comm.round_history,
            },
            runtime_sec=runtime_sec,
            extra={'num_params': n_params},
        )

    print(
        'FedAtt File: {:} Type: {:} epsilon: {:.2f} MSE: {:.4f} RMSE: {:.4f} MAE: {:.4f} NRMSE: {:.4f} R2: {:.4f} '
        'UplinkMB: {:.2f} TotalMB: {:.2f}'.format(
            args.file, args.type, args.epsilon,
            eval_metrics['mse'], eval_metrics['rmse'], eval_metrics['mae'],
            eval_metrics['nrmse'], eval_metrics['r2'],
            comm_summary['uplink_mb'], comm_summary['total_mb'],
        )
    )
