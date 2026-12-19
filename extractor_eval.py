import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from model_utils import get_model as get_adaface_model



from utils import CustomDataset, custom_accuracy_report, load_and_extract_eval_paths, extract_dataset_embs_and_labels, extract_dataset_embeddings
from utils import loading_function_dict
from SVM_utils import train_svc_on_embeddings, SVCWrapper
from torch.utils.data import DataLoader
from robustess_utils import extract_robustness

def convert_distance_dile_to_dataframe(input_file):
    """
    Convert a distance file in dile format to a DataFrame.
    The input file is expected to have lines in the format: "id1 id2 distance"
    """


    data = []
    with open(input_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                img_1, img_2, distance = parts
                data.append((img_1, img_2, float(distance)))


    df = pd.DataFrame(data, columns=['img_1', 'img_2', 'distance'])

    df["id1"] = df["img_1"].apply(lambda x: "_".join(x.split("_")[:-1]))
    df["id2"] = df["img_2"].apply(lambda x: "_".join(x.split("_")[:-1]))
    df["is_same"] = df["id1"] == df["id2"]
    return df

def compute_accuracies(distances_df):
    is_same = np.bool_(distances_df["is_same"].values)
    distances = np.float32(distances_df["distance"].values)
    potential_thres = np.sort(np.unique(distances))

    nb_neg = np.sum(~is_same)
    nb_pos = np.sum(is_same)
    best_acc = 0
    best_thres = 0
    for thres in potential_thres:
        tpr = np.sum((distances[is_same] <= thres)) / nb_pos
        tnr = np.sum((distances[~is_same] > thres)) / nb_neg

        acc = (tpr + tnr) / 2
        if acc > best_acc:
            best_acc = acc
            best_thres = thres
    return best_acc, best_thres


def eval_ethny_perf(output_folder: str, ethny_eval_dict: dict, 
                   model_arch: str, weights_path:str, train_dataset = "BUPT_train",val_dataset_list = ["BUPT_val", "BUPT_test", "RFW", "BFW"], nb_ids_train_set = 10000, nb_imgs_per_id_train_set = 5,  
                   batch_size: int =64, num_workers: int =4, svc_kernel = "rbf",robustness_dict=None, no_ethny_eval=False):
    # TO  BE CHANGED 
    import gc 
    evaluation_results_list = [] 

    if robustness_dict is not None:
        robustness_results_list = []

    model_paths = [os.path.join(weights_path, name) for name in os.listdir(weights_path) if (name.endswith(".ckpt") or name.endswith(".pt"))and "last" not in name]
    if "epoch=" in model_paths[0]:
        model_paths = list(sorted(model_paths, key=lambda x: int(x.split("epoch=")[-1].split("-")[0])))
    else:
        model_paths = list(sorted(model_paths, key=lambda x: int(x.split("_")[-1].split(".")[0])))

    eval_set_images_path_dict = load_and_extract_eval_paths(ethny_eval_dict,[train_dataset] + val_dataset_list)
    print("eval set images path dict", eval_set_images_path_dict, "train dataset is", train_dataset, flush=True)

    if robustness_dict is not None:
        robustness_set_images_path_dict = load_and_extract_eval_paths(robustness_dict,val_dataset_list)
        print("robustness set images path dict", robustness_set_images_path_dict, flush=True)



    for model_path in tqdm(model_paths, desc="Evaluating models"):
        gc.collect()
        model_name = os.path.basename(os.path.dirname(model_path))
        model_epoch = model_path.split("epoch=")[-1].split("-")[0] if "epoch=" in model_path else model_path.split("_")[-1].split(".")[0]

        model, device, transform = get_adaface_model(model_path, model_arch)
        print("#" * 80)
        print(f"Evaluating model {model_path} ")

        _, metadata_path, id_column, column_name = ethny_eval_dict[train_dataset]


        train_src_set = eval_set_images_path_dict[train_dataset]
        loading_function = loading_function_dict[train_dataset.split("_")[0]]
        train_metadata = loading_function(metadata_path, id_column=id_column, ethny_column=column_name)

        train_embeddings, train_labels, train_classes, train_img_paths = extract_dataset_embs_and_labels(model, device, transform, train_dataset, train_src_set, train_metadata, id_column, column_name, batch_size=batch_size, num_workers=num_workers, nb_ids=nb_ids_train_set, nb_imgs_per_id=nb_imgs_per_id_train_set)

        ## FITTING SVC ON TRAIN DATA
        class_weights = None
        svc_model, label_encoder, train_predicted_labels, train_true_labels = train_svc_on_embeddings(train_embeddings, train_labels, kernel=svc_kernel, class_weight=class_weights)
        ### report accuracy on train set
        print(f"Training set ({train_dataset}) performance:")
        train_report = custom_accuracy_report(train_true_labels, train_predicted_labels, target_names=label_encoder.classes_, print_report=True)
        evaluation_results_list.append({
            "task": "ethny_prediction",
            "model_name": model_name,
            "weights": os.path.basename(model_path),
            "epoch": model_epoch,
            "train_dataset": train_dataset,
            "eval_set": train_dataset,
            "svc_kernel": svc_kernel,
            "class_weights": str(class_weights),
            "global_accuracy": train_report[1],
            "weighted_global_accuracy": train_report[2],
            "nb_ids_train_set": nb_ids_train_set,
            "nb_imgs_per_id_train_set": nb_imgs_per_id_train_set,
            **{f"{cls}_{metric}": value for cls, metrics in train_report[0].items() for metric, value in metrics.items()}
        })

        for eval_set in val_dataset_list:
            if (not(no_ethny_eval)  and eval_set in ethny_eval_dict.keys()):
                print(f"Evaluating on {eval_set} dataset...", flush=True)
                _, metadata_path, id_column, column_name = ethny_eval_dict[eval_set]
                eval_set_src = eval_set_images_path_dict[eval_set]
                loading_function = loading_function_dict[eval_set.split("_")[0]]
                metadata = loading_function(metadata_path, id_column=id_column, ethny_column=column_name)
                metadata_id_column = "name"

                eval_embeddings, eval_labels, eval_classes, eval_img_paths = extract_dataset_embs_and_labels(model, device, transform, eval_set,eval_set_src, metadata, metadata_id_column, column_name, batch_size=batch_size, num_workers=num_workers)
                eval_labels = label_encoder.transform(eval_labels)
                eval_predicted_labels = svc_model.predict(eval_embeddings)

                if not(no_ethny_eval):
                    
                    eval_report = custom_accuracy_report(eval_labels, eval_predicted_labels, target_names=label_encoder.classes_, print_report=True)

                    perf_dict, global_acc, weighted_global_acc = eval_report
                    evaluation_results_list.append({
                        "model_name": model_name,
                        "task": "ethny_prediction",
                        "weights": os.path.basename(model_path),
                        "epoch": model_epoch,
                        "train_dataset": train_dataset,
                        "eval_set": eval_set,
                        "svc_kernel": svc_kernel,
                        "class_weights": str(class_weights),
                        "global_accuracy": global_acc,
                        "weighted_global_accuracy": weighted_global_acc,
                        "nb_ids_train_set": nb_ids_train_set,
                        "nb_imgs_per_id_train_set": nb_imgs_per_id_train_set,
                        **{f"{cls}_{metric}": value for cls, metrics in perf_dict.items() for metric, value in metrics.items()}
                    })


                if robustness_dict is not None and eval_set in robustness_dict:
                    predicted_labels_str = label_encoder.inverse_transform(eval_predicted_labels)
                    final_quality_df = extract_robustness(predicted_labels_str, eval_img_paths, eval_classes, model_name, model_path, model_epoch, train_dataset, eval_set, svc_kernel, class_weights,  nb_ids_train_set, nb_imgs_per_id_train_set)
                    robustness_results_list.append(final_quality_df)

                del eval_embeddings
                del eval_labels
                del eval_classes
                del eval_img_paths

            elif robustness_dict is not None and eval_set in robustness_dict:
                if not(no_ethny_eval) and eval_set in ethny_eval_dict.keys():
                    continue
                print(f"Evaluating robustness on {eval_set} dataset...", flush=True)
                _, metadata_path, id_column, column_name = robustness_dict[eval_set]
                eval_set_src = robustness_set_images_path_dict[eval_set]
                loading_function = loading_function_dict[eval_set.split("_")[0]]
                metadata = loading_function(metadata_path, id_column, column_name)
                metadata_id_column = "name"
                eval_embeddings, eval_labels, eval_classes, eval_img_paths = extract_dataset_embs_and_labels(model, device, transform, eval_set,eval_set_src, metadata, metadata_id_column, column_name, batch_size=batch_size, num_workers=num_workers)
                eval_labels = label_encoder.transform(eval_labels)
                eval_predicted_labels = svc_model.predict(eval_embeddings)
                predicted_labels_str = label_encoder.inverse_transform(eval_predicted_labels)
                final_quality_df = extract_robustness(predicted_labels_str, eval_img_paths, eval_classes, model_name, model_path, model_epoch, train_dataset, eval_set, svc_kernel, class_weights,  nb_ids_train_set, nb_imgs_per_id_train_set)
                robustness_results_list.append(final_quality_df)
            else:
                raise

        train_embeddings = None
        train_labels = None
        train_classes = None
        train_img_paths = None

        eval_embeddings = None
        eval_labels = None
        eval_classes = None
        eval_img_paths = None

    
    if not(no_ethny_eval):
        results_df = pd.DataFrame(evaluation_results_list)
    else:
        results_df = None
    
    if robustness_dict is not None and len(robustness_results_list)>0:
        robustness_df = pd.concat(robustness_results_list, axis=0, ignore_index=True)
    else:    
        robustness_df = None
    return results_df, robustness_df

        
        
        
def eval_gender_perf(output_folder: str, gender_eval_dict: dict, 
                   model_arch: str, weights_path:str, train_dataset = "BUPT_train",val_dataset_list = ["BUPT_val", "BUPT_test", "RFW", "BFW"], nb_ids_train_set = 10000, nb_imgs_per_id_train_set = 5,  
                   batch_size: int =64, num_workers: int =4, svc_kernel = "rbf",robustness_dict=None, no_gender_eval=False):
    # TO  BE CHANGED 
    import gc 
    evaluation_results_list = [] 

    if robustness_dict is not None:
        robustness_results_list = []

    model_paths = [os.path.join(weights_path, name) for name in os.listdir(weights_path) if (name.endswith(".ckpt") or name.endswith(".pt"))and "last" not in name]
    if "epoch=" in model_paths[0]:
        model_paths = list(sorted(model_paths, key=lambda x: int(x.split("epoch=")[-1].split("-")[0])))
    else:
        model_paths = list(sorted(model_paths, key=lambda x: int(x.split("_")[-1].split(".")[0])))

    eval_set_images_path_dict = load_and_extract_eval_paths(gender_eval_dict,[train_dataset] + val_dataset_list)
    print("eval set images path dict", eval_set_images_path_dict, "train dataset is", train_dataset, flush=True)

    if robustness_dict is not None:
        robustness_set_images_path_dict = load_and_extract_eval_paths(robustness_dict,val_dataset_list)
        print("robustness set images path dict", robustness_set_images_path_dict, flush=True)



    for model_path in tqdm(model_paths, desc="Evaluating models"):
        gc.collect()
        model_name = os.path.basename(os.path.dirname(model_path))
        model_epoch = model_path.split("epoch=")[-1].split("-")[0] if "epoch=" in model_path else model_path.split("_")[-1].split(".")[0]

        model, device, transform = get_adaface_model(model_path, model_arch)
        print("#" * 80)
        print(f"Evaluating model {model_path} ")

        _, metadata_path, id_column, column_name = gender_eval_dict[train_dataset]


        train_src_set = eval_set_images_path_dict[train_dataset]
        loading_function = loading_function_dict[train_dataset.split("_")[0]]
        train_metadata = loading_function(metadata_path, id_column=id_column)
        train_embeddings, train_labels, train_classes, train_img_paths = extract_dataset_embs_and_labels(model, device, transform, train_dataset, train_src_set, train_metadata, id_column, column_name, batch_size=batch_size, num_workers=num_workers, nb_ids=nb_ids_train_set, nb_imgs_per_id=nb_imgs_per_id_train_set)
        ## FITTING SVC ON TRAIN DATA
        class_weights = "balanced"
        svc_model, label_encoder, train_predicted_labels, train_true_labels = train_svc_on_embeddings(train_embeddings, train_labels, kernel=svc_kernel, class_weight=class_weights)
        ### report accuracy on train set
        print(f"Training set ({train_dataset}) performance:")
        train_report = custom_accuracy_report(train_true_labels, train_predicted_labels, target_names=label_encoder.classes_, print_report=True)
        evaluation_results_list.append({
            "task": "gender_prediction",
            "model_name": model_name,
            "weights": os.path.basename(model_path),
            "epoch": model_epoch,
            "train_dataset": train_dataset,
            "eval_set": train_dataset,
            "svc_kernel": svc_kernel,
            "class_weights": str(class_weights),
            "global_accuracy": train_report[1],
            "weighted_global_accuracy": train_report[2],
            "nb_ids_train_set": nb_ids_train_set,
            "nb_imgs_per_id_train_set": nb_imgs_per_id_train_set,
            **{f"{cls}_{metric}": value for cls, metrics in train_report[0].items() for metric, value in metrics.items()}
        })

        for eval_set in val_dataset_list:
            if (not(no_gender_eval)  and eval_set in gender_eval_dict.keys()):
                print(f"Evaluating on {eval_set} dataset...", flush=True)
                _, metadata_path, id_column, column_name = gender_eval_dict[eval_set]
                eval_set_src = eval_set_images_path_dict[eval_set]
                loading_function = loading_function_dict[eval_set.split("_")[0]]
                metadata = loading_function(metadata_path, id_column=id_column)
                metadata_id_column = "name"
                eval_embeddings, eval_labels, eval_classes, eval_img_paths = extract_dataset_embs_and_labels(model, device, transform, eval_set,eval_set_src, metadata, metadata_id_column, column_name, batch_size=batch_size, num_workers=num_workers)
                eval_labels = label_encoder.transform(eval_labels)
                eval_predicted_labels = svc_model.predict(eval_embeddings)

                if not(no_gender_eval):
                    
                    eval_report = custom_accuracy_report(eval_labels, eval_predicted_labels, target_names=label_encoder.classes_, print_report=True)

                    perf_dict, global_acc, weighted_global_acc = eval_report
                    evaluation_results_list.append({
                        "model_name": model_name,
                        "task": "gender_prediction",
                        "weights": os.path.basename(model_path),
                        "epoch": model_epoch,
                        "train_dataset": train_dataset,
                        "eval_set": eval_set,
                        "svc_kernel": svc_kernel,
                        "class_weights": str(class_weights),
                        "global_accuracy": global_acc,
                        "weighted_global_accuracy": weighted_global_acc,
                        "nb_ids_train_set": nb_ids_train_set,
                        "nb_imgs_per_id_train_set": nb_imgs_per_id_train_set,
                        **{f"{cls}_{metric}": value for cls, metrics in perf_dict.items() for metric, value in metrics.items()}
                    })


                if robustness_dict is not None and eval_set in robustness_dict:
                    predicted_labels_str = label_encoder.inverse_transform(eval_predicted_labels)
                    final_quality_df = extract_robustness(predicted_labels_str, eval_img_paths, eval_classes, model_name, model_path, model_epoch, train_dataset, eval_set, svc_kernel, class_weights,  nb_ids_train_set, nb_imgs_per_id_train_set)
                    robustness_results_list.append(final_quality_df)

                del eval_embeddings
                del eval_labels
                del eval_classes
                del eval_img_paths

            elif robustness_dict is not None and eval_set in robustness_dict:
                if not(no_gender_eval) and eval_set in gender_eval_dict.keys():
                    continue
                print(f"Evaluating robustness on {eval_set} dataset...", flush=True)
                _, metadata_path, id_column, column_name = robustness_dict[eval_set]
                eval_set_src = robustness_set_images_path_dict[eval_set]
                loading_function = loading_function_dict[eval_set.split("_")[0]]
                metadata = loading_function(metadata_path, id_column, column_name)
                metadata_id_column = "name"
                eval_embeddings, eval_labels, eval_classes, eval_img_paths = extract_dataset_embs_and_labels(model, device, transform, eval_set,eval_set_src, metadata, metadata_id_column, column_name, batch_size=batch_size, num_workers=num_workers)
                eval_labels = label_encoder.transform(eval_labels)
                eval_predicted_labels = svc_model.predict(eval_embeddings)
                predicted_labels_str = label_encoder.inverse_transform(eval_predicted_labels)
                final_quality_df = extract_robustness(predicted_labels_str, eval_img_paths, eval_classes, model_name, model_path, model_epoch, train_dataset, eval_set, svc_kernel, class_weights,  nb_ids_train_set, nb_imgs_per_id_train_set)
                robustness_results_list.append(final_quality_df)
            else:
                raise

        train_embeddings = None
        train_labels = None
        train_classes = None
        train_img_paths = None

        eval_embeddings = None
        eval_labels = None
        eval_classes = None
        eval_img_paths = None

    
    if not(no_gender_eval):
        results_df = pd.DataFrame(evaluation_results_list)
    else:
        results_df = None
    if robustness_dict is not None:
        robustness_df = pd.concat(robustness_results_list, axis=0, ignore_index=True)
    else:    
        robustness_df = None
    
    return results_df, robustness_df



def  extract_inference_set_path(inference_set):
    extracted_path = inference_set
    return extracted_path

def train_model_and_infer_ethny(model_arch: str, weights_path:str,inference_set_path: str, ethny_eval_dict: dict, 
                                train_dataset = "BUPT_train", nb_ids_train_set = 20000, nb_imgs_per_id_train_set = 5,
                                svc_kernel = "rbf", class_weights = None, 
                                batch_size: int =512, svm_batch_size = 1000, num_workers: int =24,
                                svc_model_path=None, label_encoder_path=None, C = 1.0, return_logits=False, use_prior=False):
    inference_set = extract_inference_set_path(inference_set_path)
    model, device, transform = get_adaface_model(weights_path, model_arch)
    if svc_model_path is None:
        _, metadata_path, id_column, column_name = ethny_eval_dict[train_dataset]
        eval_set_images_path_dict = load_and_extract_eval_paths(ethny_eval_dict, [train_dataset])
        train_src_set = eval_set_images_path_dict[train_dataset]
        loading_function = loading_function_dict[train_dataset.split("_")[0]]
        train_metadata = loading_function(metadata_path, id_column=id_column, ethny_column=column_name)
        train_embeddings, train_labels, train_classes, train_img_paths = extract_dataset_embs_and_labels(model, device, transform, train_dataset, train_src_set, train_metadata, id_column, column_name, batch_size=batch_size, num_workers=num_workers, nb_ids=nb_ids_train_set, nb_imgs_per_id=nb_imgs_per_id_train_set)
        svc_model, label_encoder, train_predicted_labels, train_true_labels = train_svc_on_embeddings(train_embeddings, train_labels, kernel=svc_kernel, class_weight=class_weights, batch_size=svm_batch_size, C=C)
    else:
        assert label_encoder_path is not None, "label_encoder_path must be provided when loading a pre-trained SVC model."
        import pickle
        with open(svc_model_path, 'rb') as f:
            svc_model = pickle.load(f)
            svc_model.batch_size = svm_batch_size
            ### loop over the attributes of the loaded svc model, check if some are missing compared to the current svc implementation, and if so add them with default values (this is to avoid errors when loading older svc models that might not have all the attributes of the current implementation)
            loaded_svc_attributes = set(dir(svc_model))
            updated_model = SVCWrapper(kernel=svc_kernel, class_weight=class_weights, batch_size=svm_batch_size, C=C)
            current_svc_attributes = set(dir(updated_model))

            missing_attributes = current_svc_attributes - loaded_svc_attributes
            if len(missing_attributes) > 0:
                print("Warning: the loaded SVC model is missing the following attributes compared to the current SVC implementation: \n")
                for attr in missing_attributes:
                        print("setting missing attribute", attr, "to default value", getattr(updated_model, attr))
                
                print("reinitializing the SVC model with the loaded parameters and the added missing attributes...")
                for attr in loaded_svc_attributes:
                    ## check if attr is a function or a variable 
                    if not callable(getattr(svc_model, attr)) and not attr.startswith("__"):
                        setattr(updated_model, attr, getattr(svc_model, attr))
                del svc_model
                svc_model = updated_model

                
        with open(label_encoder_path, 'rb') as f:
            label_encoder = pickle.load(f)
    inference_embeddings,inference_img_paths = extract_dataset_embeddings(model, device, transform, inference_set, batch_size=batch_size, num_workers=num_workers, tqdm_log=True)
    if not return_logits:
        inference_predicted_labels = svc_model.predict(inference_embeddings)
    else:
        inference_predicted_labels, inference_predicted_logits = svc_model.predict(inference_embeddings, return_logits=return_logits, use_prior=use_prior)
    predicted_labels_str = label_encoder.inverse_transform(inference_predicted_labels)
    df_result_doct = {"image_path": inference_img_paths, "predicted_label": predicted_labels_str}
    if return_logits:
            for idx, class_name in enumerate(label_encoder.classes_):
                df_result_doct[f"logit_{class_name}"] = inference_predicted_logits[:, idx]
    result_df = pd.DataFrame(df_result_doct)
    return result_df, svc_model, label_encoder

def train_model_and_infer_gender(model_arch: str, weights_path:str,inference_set_path: str, gender_eval_dict: dict, 
                                 train_dataset = "BUPT_train", nb_ids_train_set = 20000, nb_imgs_per_id_train_set = 5,
                                 svc_kernel = "rbf", class_weights = "balanced", 
                                 batch_size: int =512, svm_batch_size = 1000, num_workers: int =24, 
                                 svc_model_path=None, label_encoder_path=None, C = 1.0, return_logits=False, use_prior=False):
    inference_set = extract_inference_set_path(inference_set_path)
    model, device, transform = get_adaface_model(weights_path, model_arch)
    if svc_model_path is None:
        _, metadata_path, id_column, column_name = gender_eval_dict[train_dataset]
        eval_set_images_path_dict = load_and_extract_eval_paths(gender_eval_dict, [train_dataset])
        train_src_set = eval_set_images_path_dict[train_dataset]
        loading_function = loading_function_dict[train_dataset.split("_")[0]]
        train_metadata = loading_function(metadata_path, id_column=id_column)
        train_embeddings, train_labels, train_classes, train_img_paths = extract_dataset_embs_and_labels(model, device, transform, train_dataset, train_src_set, train_metadata, id_column, column_name, batch_size=batch_size, num_workers=num_workers, nb_ids=nb_ids_train_set, nb_imgs_per_id=nb_imgs_per_id_train_set)
        svc_model, label_encoder, train_predicted_labels, train_true_labels = train_svc_on_embeddings(train_embeddings, train_labels, kernel=svc_kernel, class_weight=class_weights, batch_size=svm_batch_size, C=C)
    else:
        assert label_encoder_path is not None, "label_encoder_path must be provided when loading a pre-trained SVC model."
        import pickle
        with open(svc_model_path, 'rb') as f:
            svc_model = pickle.load(f)
            svc_model.batch_size = svm_batch_size
            ### loop over the attributes of the loaded svc model, check if some are missing compared to the current svc implementation, and if so add them with default values (this is to avoid errors when loading older svc models that might not have all the attributes of the current implementation)
            loaded_svc_attributes = set(dir(svc_model))
            updated_model = SVCWrapper(kernel=svc_kernel, class_weight=class_weights, batch_size=svm_batch_size, C=C)
            current_svc_attributes = set(dir(updated_model))

            missing_attributes = current_svc_attributes - loaded_svc_attributes
            if len(missing_attributes) > 0:
                print("Warning: the loaded SVC model is missing the following attributes compared to the current SVC implementation: \n")
                for attr in missing_attributes:
                        print("setting missing attribute", attr, "to default value", getattr(updated_model, attr))
                
                print("reinitializing the SVC model with the loaded parameters and the added missing attributes...")
                for attr in loaded_svc_attributes:
                    ## check if attr is a function or a variable 
                    if not callable(getattr(svc_model, attr)) and not attr.startswith("__"):
                        setattr(updated_model, attr, getattr(svc_model, attr))
                del svc_model
                svc_model = updated_model

             
        with open(label_encoder_path, 'rb') as f:
            label_encoder = pickle.load(f)
    inference_embeddings,inference_img_paths = extract_dataset_embeddings(model, device, transform, inference_set, batch_size=batch_size, num_workers=num_workers, tqdm_log=True)
    if not return_logits:
        inference_predicted_labels = svc_model.predict(inference_embeddings)
    else:
        inference_predicted_labels, inference_predicted_logits = svc_model.predict(inference_embeddings, return_logits=return_logits, use_prior=use_prior)
    predicted_labels_str = label_encoder.inverse_transform(inference_predicted_labels)
    df_result_doct = {"image_path": inference_img_paths, "predicted_label": predicted_labels_str}
    if return_logits:
            for idx, class_name in enumerate(label_encoder.classes_):
                df_result_doct[f"logit_{class_name}"] = inference_predicted_logits[:, idx]
    result_df = pd.DataFrame(df_result_doct)
    return result_df, svc_model, label_encoder

