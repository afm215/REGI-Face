import pandas as pd 
import os
from tqdm import tqdm
import numpy as np
def get_sample_max_and_prop(value, count_np):
    """
    Compute the maximum value and its proportion in a sample.
    INPUT:
        - value: unique values of the attribute
        - count_np: counts of each unique value
    OUTPUT: maximum value, proportion of the maximum value, and the majority value
    """
    majority_value = value[np.argmax(count_np)]

    max_ = count_np.max()
    prop = max_ / count_np.sum()

    return max_, prop, majority_value

def get_sample_hoe(value, count_np, nb_possible_values):
    """
    Compute the Hoeffding bound for a sample.
    INPUT:
        - value: unique values of the attribute
        - count_np: counts of each unique value
        - nb_possible_values: number of possible values for the attribute
    """
    prop = count_np / count_np.sum()
    hoe = -1 / np.log(nb_possible_values) * (prop * np.log(prop)).sum()
    return hoe

def get_quality_metric_from_dataframe(df: pd.DataFrame, attr, id):
    """
    Run quality metric for a trainlike set.
    INPUT:
        - df: Panda dataframe whose columns should be id and attr
    OUTPUT: perform a mima, mama and hoe
    """
    nb_possible_values = len(df[attr].unique())
    print("unique attr value", nb_possible_values)
    
    grouped_by_id = df.groupby(id)
    results = []
    for group_id, group in tqdm(grouped_by_id):
        value, count = np.unique(group[attr].values, return_counts=True)
        count_np = count.astype(np.float32)
        
        max_, prop, majority_value = get_sample_max_and_prop(value, count_np)
        hoe = get_sample_hoe(value, count_np, nb_possible_values)

        
        results.append({
            "id": group_id,
            "majority_value": majority_value,
            "max": max_,
            "prop": prop,
            "hoe": hoe,
            "nb_imgs": len(group),

        })

    results_df = pd.DataFrame(results)
    mima, mama = results_df["prop"].mean(), results_df["max"].sum() / len(df)
    hoe = results_df["hoe"].mean()
    return results_df, {
        "mima": mima,
        "mama": mama,
        "hoe": hoe
    }


def extract_robustness(predicted_labels_str, eval_img_paths, eval_classes, model_name, model_path, model_epoch, train_dataset, eval_set, svc_kernel, class_weights, nb_ids_train_set, nb_imgs_per_id_train_set):
    
    input_robustess_dict = {"paths": eval_img_paths, "name":eval_classes, "labels":predicted_labels_str}
    input_robustess_df = pd.DataFrame(input_robustess_dict)
    quality_df, overall_metrics = get_quality_metric_from_dataframe(input_robustess_df, "labels",  "name")
    overall_metrics["majority_value"] = "Overall"
    overall_metrics_df = pd.DataFrame([overall_metrics])
    group_wise_quality_df = quality_df.groupby("majority_value").agg({
        "hoe": "mean",
        "prop": "mean",  # mima
        #### max should be aggragated by sum of "max" column divided by the the sum of the max column divided by the corresponding prop
        "max": lambda x : (x).sum() / (x / quality_df.loc[x.index, "prop"]).sum()
    }).reset_index().rename(columns={"prop": "mima", "max": "mama"})

    final_quality_df = pd.concat([group_wise_quality_df, overall_metrics_df], axis=0, ignore_index=True)
    data_to_add = {
    "model_name": model_name,
    "task": "robustness",
    "weights": os.path.basename(model_path),
    "epoch": model_epoch,
    "train_dataset": train_dataset,
    "eval_set": eval_set,
    "svc_kernel": svc_kernel,
    "class_weights": str(class_weights),
    "nb_ids_train_set": nb_ids_train_set,
    "nb_imgs_per_id_train_set": nb_imgs_per_id_train_set
    }
    for key, value in data_to_add.items():
        final_quality_df[key] = final_quality_df["majority_value"].apply(lambda x: value)
    return final_quality_df