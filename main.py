import argparse
import time
import os
import copy
import joblib
import random
import numbers

from config import Config
import numpy as np
import pandas as pd
import torch
import sys
import importlib
from sklearn.model_selection import train_test_split
from AdaLQO import utils as utils
from AdaLQO.utils import plot_res, pred_single_query
from AdaLQO.shift_detector import mmd, ws, ks_values_pca
import AdaLQO.replay_buffer as re_buf
import AdaLQO.shift_detector as det
from AdaLQO import dist_scores as dist_scores
from AdaLQO import degrad_detector as detector

# import AdaLQO.dist_scores as dist_scores

sys.path.insert(0, 'bao_server')
import bao_server.model as bao_model

from config import Config

logger = Config.setup_logging()


def init_bao_model(train_data):
    X, y = utils.get_training_data(train_data)
    return X, y, train_bao_model(X, y)


def train_bao_model(X, y):
    model = bao_model.BaoRegression(have_cache_data=False, verbose=False)
    model.fit_feature_extractor(X, y)
    idx_list, current_losses, replay_idx_list, replay_losses_list = model.fit_model(X, y, seed=42, ada_size=False)

    return model


def retrain(latest_buffer):
    x_train_all = []
    y_train_all = []
    for (plan, y_i) in latest_buffer:
        x_train_all.append(plan)
        y_train_all.append(y_i)

    print(f"training data with {len(x_train_all)} samples")
    new_model = train_bao_model(x_train_all, y_train_all)
    base_embedding = det.embedding_plans(new_model, x_train_all)
    return new_model, base_embedding

    return model


def train_detector(bao_ori, det_df, base_embedding):
    # importlib.reload(dist_scores)
    detect_df = dist_scores.analyze_regret_each_query(bao_ori, det_df, base_embedding)
    det_X = detect_df[dist_fetures]
    det_y = np.where((np.log10(detect_df["pred_res"].apply(lambda x: x["regret"])) > threshold), 1, 0)
    svm_model, svm_search = detector.train_svm_classifier(det_X, det_y)
    return svm_model, svm_search


INIT_TRAIN_NUM = 200
ALPHAS = [0.8, 0.7, 0.6, 0.5, 0.4]
BUFFER = 'rs'
# BUF_SIZES = [150, 200, 250, 300, 400]
BUF_SIZES = [200]
concentration = 0.1
SEED = 42
dist_fetures = [
    # "query_id",
    "mmd", "energy_distance", "wasserstein", "ks", "js_divergence", "js_distance", "kl_x_to_y",
    "kl_y_to_x", "symmetric_kl"]
threshold = 0.7

# 1.1 Load all datasets - queries, plans, latecies
logger.info('Start loading dataset...')
df = pd.read_pickle("dataset/tpc-ds/data_df.pkl")
df = df[df['latency_list'].map(len) == 13].drop_duplicates(subset=['query_id']).reset_index(drop=True)
logger.info(f"filtered_df.shape:{df.shape}")

df = df[['query_id', 'latency_list', 'plans']]
# importlib.reload(utils)
# df["cost_list"] = df["plans"].apply(utils.extract_cost_list)
df["join_count"] = df["plans"].apply(lambda plans: utils.count_plan_joins(plans[0]))
#
df = df.sort_values("join_count").reset_index(drop=True)
df = df.drop(columns=["join_count"])

# df = df[:320] # TODO:// remove later, for speed up debugging only

# Split dataset into: init [200], detector training [5600], CL [2400]

from sklearn.model_selection import train_test_split

init_df = df[:INIT_TRAIN_NUM]
remain_def = df[INIT_TRAIN_NUM:]
# train_df, test_df = train_test_split(df[INIT_TRAIN_NUM:], test_size=0.3, random_state=SEED)
## TODO:// Another way to split the dataset
# split_idx = int(len(remain_def) * 0.7)
# det_df = remain_def.iloc[:split_idx].copy()
# cl_df = remain_def.iloc[split_idx:].copy()

det_df, cl_df = train_test_split(remain_def, test_size=0.3, random_state=42)

det_df = det_df.sort_index()
cl_df = cl_df.sort_index()

for alpha in ALPHAS:
    for BUF_SIZE in BUF_SIZES:
        logger.info(f"Start sorted_continual learing with alpha = {alpha}")

        # Init: bao_model, base_embedding, detector train set (query_embedding => dist scores, Reg_log)
        X_init, y_init, bao_ori = init_bao_model(init_df)
        base_embedding = det.embedding_plans(bao_ori, X_init)

        # Prediction res for detector training
        train_set = utils.pred_many(bao_ori, det_df)

        svm_model, _ = train_detector(bao_ori, det_df, base_embedding)

        res_static_bao = utils.pred_many(bao_ori, cl_df)
        res_static_bao.to_csv(f"results/sorted_latency/bao_res_alpha{alpha}.csv")

        # 4. Create & init buffer
        num_queries_seen_far = 0
        latest_buffer = []
        # handler_buffer = re_buf.summarizer(buffer_limit=buffer_size, loss_ada=False,
        #                                        concentration=concentration,
        #                                        is_move=False)

        # Add init training queries to the replay buffer
        for i in range(len(X_init)):
            if len(latest_buffer) < BUF_SIZE * 13:
                latest_buffer.append((X_init[i], y_init[i]))
            else:
                random_i = random.uniform(0, 1)
                if random_i < float(len(latest_buffer)) / (num_queries_seen_far + 1):
                    latest_buffer.pop(random.randint(0, BUF_SIZE * 13 - 1))
                    latest_buffer.append((X_init[i], y_init[i]))
            num_queries_seen_far += 1

        # 5. Continue learning
        from sklearn.preprocessing import StandardScaler

        total_deg_counter = 0
        counter = 0
        retrain_num = 0
        cl_res_list = []
        x_train_all = []
        y_train_all = []
        cl_model = copy.deepcopy(bao_ori)
        for index, row in cl_df.iterrows():
            X_new = row["plans"]
            y_new = row["latency_list"]

            if counter / BUF_SIZE >= alpha:  # Retrain Bao model, get new base_embedding, and detector
                retrain_num += 1
                logger.info(f"Retraining {retrain_num} when in index :{index}, Counter = {counter}")
                cl_model, base_embedding = retrain(latest_buffer)
                svm_model, _ = train_detector(cl_model, det_df, base_embedding)
                counter = 0

            cur_embedding = det.embedding_single_query(cl_model, X_new)
            base_embedding = utils.to_numpy(base_embedding)
            scaler = StandardScaler()
            scaler.fit(base_embedding)
            base_scaled = scaler.transform(base_embedding)
            cur_scaled = scaler.transform(cur_embedding)

            scores = dist_scores.record_regret(cl_model, cur_scaled, base_scaled)
            selected_scores = {k: scores[k] for k in dist_fetures}
            selected_scores = pd.DataFrame([selected_scores])
            is_degrad = svm_model.predict(selected_scores)
            # print(f"Query {index} is degrading: {is_degrad[0]}")

            res = pred_single_query(cl_model, row)
            cl_res_list.append(res)

            # if not is_degrad:
            # if res["bao_latency"] / res["optimal_latency"] < 5.01:
            if is_degrad[0]:
                counter += 1
                total_deg_counter += 1
                for i in range(len(X_new)):
                    if len(latest_buffer) < BUF_SIZE * 13:
                        latest_buffer.append((X_new[i], y_new[i]))
                    else:
                        random_i = random.uniform(0, 1)
                        if random_i < float(len(latest_buffer)) / (num_queries_seen_far + 1):
                            latest_buffer.pop(random.randint(0, len(latest_buffer) - 1))
                            latest_buffer.append((X_new[i], y_new[i]))
                    num_queries_seen_far += 1
            # else:
            #     # logger.info(f"Query {index} degradation is detected! {is_degrad[0]}")
            #     latest_buffer.append((X_new[i], y_new[i]))
            #     if len(latest_buffer) > BUF_SIZE * 13: # remove the head elements
            #         latest_buffer = latest_buffer[len(latest_buffer) - BUF_SIZE*13:]
            #     counter += 1
            #     total_deg_counter += 1

        cl_res = pd.DataFrame(cl_res_list)
        cl_res.to_csv(f"results/sorted_latency/cl_res_alpha{alpha}_buf{BUF_SIZE}_{BUFFER}.csv")
        logger.info(f"total_deg_counter:{total_deg_counter}")

logger.info("Save the result as CSV file!")