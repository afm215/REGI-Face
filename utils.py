from torch.utils.data import Dataset
import os
from PIL import Image
from tqdm import tqdm
import numpy as np

from generic_utils import flatten_paths_recursively, get_relative_path, list_only_dirs
import pandas as pd

from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import numpy as np
import random
import torch 

import time



def set_seed(seed: int, cuda_deterministic=True):
    """
    Args:
    Helper function for reproducible behavior to set the seed in `random`, `numpy`, `torch`.
        seed (`int`): The seed to set.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if cuda_deterministic:  # slower, more reproducible
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print("seed is set ", seed, flush=True)

def get_data_index_dict(dataset_name, nb_ids, nb_imgs_per_id):
    data_index_dict_path = os.path.expanduser("./iclr_indexes/data_{}_index_dict.pt".format(dataset_name))
    os.makedirs(os.path.dirname(data_index_dict_path), exist_ok=True)
    dir_path = os.path.dirname(data_index_dict_path)

    write_file_holder_path = os.path.join(dir_path, "writing_{}.lock".format(dataset_name))

    if os.path.exists(data_index_dict_path):
        while os.path.exists(write_file_holder_path):
            print("waiting to read index dict", flush=True)
            time.sleep(random.randint(1,5))
        data_index_dict = torch.load(data_index_dict_path)
        if (f"{nb_ids}_{nb_imgs_per_id}") in data_index_dict.keys():
            return data_index_dict[f"{nb_ids}_{nb_imgs_per_id}"]
        else:
            return None
    return None

def update_data_index_dict(dataset_name, nb_ids, nb_imgs_per_id, data_dict):
    data_index_dict_path = os.path.expanduser("./iclr_indexes/data_{}_index_dict.pt".format(dataset_name))
    os.makedirs(os.path.dirname(data_index_dict_path), exist_ok=True)
    dir_path = os.path.dirname(data_index_dict_path)

    write_file_holder_path = os.path.join(dir_path, "writing_{}.lock".format(dataset_name))
    while os.path.exists(write_file_holder_path):
        print("waiting to write index dict", flush=True)
        time.sleep(random.randint(1,5))
    open(write_file_holder_path, 'a').close()
    if os.path.exists(data_index_dict_path):
        data_index_dict_all = torch.load(data_index_dict_path)
    else:
        data_index_dict_all = {}
    data_index_dict_all[f"{nb_ids}_{nb_imgs_per_id}"] = data_dict
    torch.save(data_index_dict_all, data_index_dict_path)
    os.remove(write_file_holder_path)

class CustomDataset(Dataset):
    def __init__(self,dataset_name, imgs_dir, metadata, column_name, id_column,transform=None, nb_ids = None, nb_imgs_per_id = None):
        # self.ImageCacheHandler
        self.imgs_dir = imgs_dir
        self.dataset_name = dataset_name
        self.metadata = metadata.set_index(id_column, inplace=False)

        self.transform = transform
        img_dir_content = os.listdir(imgs_dir)
        self.ids_list = None
        self.img_files_list=None
        self.DataSetType = "Hierarchical" if os.path.isdir(os.path.join(imgs_dir,  img_dir_content[0])) or os.path.isdir(os.path.join(imgs_dir,  img_dir_content[1])) else "Flattened"
        self.feature_dict = {} # this is going to hurt, should store for each class  a list of tensor 512 vecortes
        self.path_dict = {}
        # check if the img_folder contains files or folders
        if nb_ids is not None:
            assert self.DataSetType == "Hierarchical", "nb_ids can only be used with hierarchical datasets"
        if self.DataSetType == "Hierarchical":

            first_folder = os.path.join(imgs_dir,  img_dir_content[0])
            self.img_files_list = []
            self.ethny_list = []
            if os.path.isfile(os.path.join(first_folder, os.listdir(first_folder)[0])):
                
                self.ids_list = list_only_dirs(imgs_dir)
                if nb_ids is not None:
                    #### random select nb_ids from ids_list
                    configuration = get_data_index_dict(self.dataset_name, nb_ids, nb_imgs_per_id)
                    if configuration is not None:
                        self.img_files_list, self.ethny_list = configuration
                        ##### check if the elt of self.ethny_list are in the metadata
                        if not self.ethny_list[0] in self.metadata[column_name].values:
                            ### update self.ethny_list
                            self.ethny_list = [self.metadata.loc[os.path.basename(os.path.dirname(name)), column_name] for name in self.img_files_list]
                        print("dataset has been intialized with existing config list", flush=True)
                        return
                    self.ids_list = random.sample(self.ids_list, nb_ids)
                for dir in self.ids_list:
                    dir_ethny = self.metadata.loc[dir, column_name] if id_column != column_name else dir
                    if nb_imgs_per_id is None:
                        self.img_files_list.extend(os.path.join(imgs_dir, dir, name) for name in os.listdir(os.path.join(imgs_dir, dir)))
                        self.ethny_list.extend([dir_ethny] * len(os.listdir(os.path.join(imgs_dir, dir))))
                    else:
                        all_imgs = os.listdir(os.path.join(imgs_dir, dir))
                        if len(all_imgs) <= nb_imgs_per_id:
                            selected_imgs = all_imgs
                        else:
                            selected_imgs = random.sample(all_imgs, nb_imgs_per_id)
                        self.img_files_list.extend(os.path.join(imgs_dir, dir, name) for name in selected_imgs)
                        self.ethny_list.extend([dir_ethny] * len(selected_imgs))
                if nb_ids is not None:
                    update_data_index_dict(self.dataset_name, nb_ids, nb_imgs_per_id, (self.img_files_list, self.ethny_list))
            else:
                raise Exception("The dataset is not hierarchical, please check the imgs_dir content")
                self.ids_list = list_only_dirs(imgs_dir)
                self.img_files_list = flatten_paths_recursively(imgs_dir, output_absolute_path=True)
        else:
            self.img_files_list=[os.path.join(self.imgs_dir, name) for name in img_dir_content]
            self.ethny_list = [self.metadata.loc[os.path.basename(name), column_name] for name in self.img_files_list]
        print("dataset has been intialized", flush=True)

       

            # selected_indices = np.random.choice(len(self.img_files_list), size=int(len(self.img_files_list) * dataset_fraction), replace=False)
            # self.img_files_list = [self.img_files_list[i] for i in selected_indices]
            # self.ethny_list = [self.ethny_list[i] for i in selected_indices]

    def __len__(self):
        return len(self.img_files_list)

    def __getitem__(self, idx):
        img_path = self.img_files_list[idx]
        try:
            image_relative_path = ".".join(get_relative_path(img_path, self.imgs_dir).split('.')[:-1])
        except Exception as e:
            print(img_path, self.imgs_dir, flush=True)
            raise e
        # if os.path.exists(os.path.join(self.output_path, image_relative_path+'.torch')):
            # embedding = torch.load(os.path.join(self.CacheHandler.cache_link, image_relative_path+'.torch'))
        
        image = Image.open(img_path).convert('RGB')
        
        image_t = self.transform(image)[None,:]
        
        if self.DataSetType == "Hierarchical":
            class_ = "/".join(image_relative_path.split("/")[:-1])            
        else:
            image_name  = os.path.basename(img_path)
            if "_" in image_name:
                class_ = "_".join(image_name.split("_")[:-1]) 
            else:
                class_ = ".".join(image_name.split(".")[:-1])

        label = self.ethny_list[idx]
        return image_t, label, class_, img_path
            
            # torch.save(embedding, os.path.join(self.output_path, image_relative_path+'.torch'))
            # return (embedding/torch.norm(embedding)), img_path
            # return (embedding/torch.norm(embedding)), img_path
    def __next__(self):
        if self.current_iter_index == self.len():
            raise StopIteration
        self.current_iter_index += 1
        return self[self.current_iter_index - 1]
class ImageDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.image_paths = list(filter(lambda x: x.endswith(('.png', '.jpg', '.jpeg')), self.image_paths))
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path)
        if self.transform:
            image = self.transform(image)
        return image, img_path

def custom_accuracy_report(y_true, y_pred, target_names=None, print_report=True):
    """
    Returns, for each class, the F1 score, precision, recall, and accuracy.
    Also returns global accuracy and weighted global accuracy (mean of class-wise accuracies).
    
    Parameters:
        y_true: np array (n_samples,) - True class labels.
        y_pred: np array (n_samples,) - Predicted class labels.
        target_names: list of str or None - Optional names for each class.
        print_report: bool - If True, prints the report to stdout.
    
    Returns:
        report: dict - Per-class metrics.
        global_accuracy: float - Overall accuracy.
        weighted_global_accuracy: float - Mean of class-wise accuracies.
    """
    classes = np.unique(y_true)
    report = {}

    for idx, cls in enumerate(classes):
        y_true_cls = (y_true == cls).astype(int)
        y_pred_cls = (y_pred == cls).astype(int)
        f1 = f1_score(y_true_cls, y_pred_cls)
        precision = precision_score(y_true_cls, y_pred_cls)
        recall = recall_score(y_true_cls, y_pred_cls)
        tpr = np.sum((y_true_cls == 1) & (y_pred_cls == 1)) / np.sum(y_true_cls == 1) if np.sum(y_true_cls == 1) > 0 else 0
        tnr = np.sum((y_true_cls == 0) & (y_pred_cls == 0)) /np.sum(y_true_cls == 0) if np.sum(y_true_cls == 0) > 0 else 0         
        accuracy = (tpr + tnr) / 2
        class_name = target_names[idx] if target_names is not None else str(cls)
        report[class_name] = {
            'f1_score': f1,
            'precision': precision,
            'recall': recall,
            'accuracy': accuracy,
            "tpr": tpr,
            "tnr": tnr
        }

    global_accuracy = accuracy_score(y_true, y_pred)
    weighted_global_accuracy = np.mean([v['tpr'] for v in report.values()])

    if print_report:
        print("Per-class metrics:")
        for cls, metrics in report.items():
            print(f"Class {cls}: F1={metrics['f1_score']:.4f}, "
                  f"Precision={metrics['precision']:.4f}, "
                  f"Recall={metrics['recall']:.4f}, "
                  f"Accuracy={metrics['accuracy'] * 100:.2f}, "
                  f"TPR={metrics['tpr']*100:.2f}, "
                  f"TNR={metrics['tnr']*100:.2f}") 
            
        print(f"\nGlobal accuracy: {global_accuracy*100:.2f}")
        print(f"Weighted global accuracy (mean of class-wise accuracies): {weighted_global_accuracy*100:.2f}")

    return report, global_accuracy, weighted_global_accuracy


def majority_pooling(series):
    """
    Returns the most common value in a pandas Series.
    """
    return series.mode()[0]

def load_bupt_metadata(metadata_path, id_column = "name", ethny_column="ethny"):
    metadata = pd.read_csv(metadata_path)[[id_column, ethny_column]]
    return metadata

def load_bfw_metadata(metadata_path, id_column = "path", ethny_column="ethny"):
    metadata = pd.read_csv(metadata_path)[[id_column, ethny_column]]
    metadata["name"] = metadata[id_column].apply(lambda x: os.path.basename(os.path.dirname(x)))
    grouped_metadata = metadata.groupby("name").agg({"ethny": majority_pooling})
    return grouped_metadata

def load_rfw_metadata(metadata_path, id_column = "face_name_align", ethny_column="ethny"):
    if id_column == "face_name_align":
        metadata = pd.read_csv(metadata_path)
        metadata["name"] = metadata["face_name_align"].apply(lambda x: os.path.basename(os.path.dirname(x)))
        grouped_metadata = metadata.groupby("name").agg({ethny_column: majority_pooling}).reset_index()
        return grouped_metadata

    else:
        raise NotImplementedError("Only face_name_align is supported as id_column")



#### metadata loading functions
def load_rfw_metadata(metadata_path, id_column = "face_name_align", ethny_column="ethny"):
    if id_column == "face_name_align":
        metadata = pd.read_csv(metadata_path)
        metadata["name"] = metadata["face_name_align"].apply(lambda x: os.path.basename(os.path.dirname(x)))
        grouped_metadata = metadata.groupby("name").agg({ethny_column: majority_pooling}).reset_index()
        return grouped_metadata

    else:
        raise NotImplementedError("Only face_name_align is supported as id_column")

def load_bupt_metadata(metadata_path, id_column = "name", ethny_column="ethny"):
    metadata = pd.read_csv(metadata_path)[[id_column, ethny_column, "gender"]]
    return metadata

def load_bfw_metadata(metadata_path, id_column = "path", ethny_column="ethny", convert_to_bupt = True):

    bfw_to_rfw_ethny_dict = {"White": "Caucasian", 
                       "Black": "African", 
                       "Asian": "Asian", 
                       "Indian": "Indian", }
    
    metadata = pd.read_csv(metadata_path)[[id_column, ethny_column, "gender"]]
    metadata["name"] = metadata[id_column].apply(lambda x: os.path.basename(os.path.dirname(x)))
    grouped_metadata = metadata.groupby("name").agg({ethny_column: majority_pooling, "gender": majority_pooling}).reset_index()
    if convert_to_bupt:
        grouped_metadata[ethny_column] = grouped_metadata[ethny_column].apply(lambda x: bfw_to_rfw_ethny_dict[x])
    return grouped_metadata

def load_fairface_metadata(metadata_path, id_column = "file", ethny_column="gender"):
    metadata = pd.read_csv(metadata_path)[[id_column, ethny_column]]
    metadata["name"] = metadata[id_column].apply(lambda x: os.path.basename(x))
    return metadata
def load_weg_metadata(metadata_path, id_column = "name", race_column="ethnicity"):
    metadata = pd.read_csv(metadata_path)[[id_column, race_column, "gender"]]
    metadata["gender"] = metadata["gender"].apply(lambda x : x.capitalize())
    return metadata
loading_function_dict = {
    "RFW": load_rfw_metadata,
    "BUPT": load_bupt_metadata,
    "BFW": load_bfw_metadata,
    "weg": load_weg_metadata
}
### datasets information

def set_eval_dict(data_path):
    """
    Sets two dicts for respectively fv sets and ethny sets.
    Check if the datasets are already extracted within the scratch_path and modified the path of images accordingly.
    Return the two dicts with the following formats:
    dataset_dict: {set_name: (imgs_dir, metadata_path, id_column, column_name)}
    Where imgs_dir is the path to the folder containing the images (extracted or compressed under an archive)
    metadata_path is the path to the metadata file
    id_column is the name of the column containing the image ids
    column_name is the name of the column containing the image attributes
    """
    fv_eval_dict = {}


    ethny_eval_dict = {}
    ethny_eval_dict["RFW"] = (os.path.expanduser("./datasets/RFW/aligned_imgs"), os.path.expanduser("./metadata/RFW/rfw_fairface_ground.csv"),'face_name_align', "ethny")
    ethny_eval_dict["BUPT_train"] = (os.path.expanduser("./datasets/BUPT/train/imgs"),os.path.expanduser("./metadata/BUPT/equalized_metadata_gender.csv"), "name", "ethny" )
    ethny_eval_dict["BUPT_val"] = (os.path.expanduser("./datasets/BUPT/val"),os.path.expanduser("./metadata/BUPT/equalized_metadata_gender.csv"), "name", "ethny" )
    ethny_eval_dict["BUPT_test"] = (os.path.expanduser("./datasets/BUPT/test"),os.path.expanduser("./metadata/BUPT/equalized_metadata_gender.csv"), "name", "ethny" )
    ethny_eval_dict["BFW"] = (os.path.expanduser("./datasets/BFW/aligned_imgs"),os.path.expanduser("./metadata/BFW/ethny_metadata.csv"), "path", "ethny")
    ethny_eval_dict["weg_test"] = (os.path.expanduser("~/datasets/weg_test/imgs.tar"), os.path.expanduser("~/datasets/weg_test/metadata.csv"), "name", "ethnicity")   
    ethny_eval_dict["weg_val"] = (os.path.expanduser("~/datasets/weg_val/imgs.tar"), os.path.expanduser("~/datasets/weg_val/metadata.csv"), "name", "ethnicity")   
    ethny_eval_dict["weg_train"] = (os.path.expanduser("~/datasets/web_train_zero/imgs.tar"), os.path.expanduser("~/datasets/web_train_zero/metadata.csv"), "name", "ethnicity")

    gender_eval_dict = {}
    gender_eval_dict["BUPT_train"] = (os.path.expanduser("./datasets/BUPT/train/imgs"), os.path.expanduser("./metadata/BUPT/equalized_metadata_gender.csv"), "name", "gender")
    gender_eval_dict["BUPT_val"] = (os.path.expanduser("./datasets/BUPT/val"), os.path.expanduser("./metadata/BUPT/equalized_metadata_gender.csv"), "name", "gender")
    gender_eval_dict["BUPT_test"] = (os.path.expanduser("./datasets/BUPT/test"), os.path.expanduser("./metadata/BUPT/equalized_metadata_gender.csv"), "name", "gender")
    gender_eval_dict["BFW"] = (os.path.expanduser("./datasets/BFW/aligned_imgs"), os.path.expanduser("./metadata/BFW/ethny_metadata.csv"), "path", "gender")
    gender_eval_dict["weg_test"] = (os.path.expanduser("~/datasets/weg_test/imgs.tar"), os.path.expanduser("~/datasets/weg_test/metadata.csv"), "name", "gender")
    gender_eval_dict["weg_val"] = (os.path.expanduser("~/datasets/weg_val/imgs.tar"), os.path.expanduser("~/datasets/weg_val/metadata.csv"), "name", "gender")
    gender_eval_dict["weg_train"] = (os.path.expanduser("~/datasets/web_train_zero/imgs.tar"), os.path.expanduser("~/datasets/web_train_zero/metadata.csv"), "name", "gender")
 
    robustness_eval_dict = {}
    robustness_eval_dict["BUPT_test"] = (os.path.expanduser("./datasets/BUPT/test"), os.path.expanduser("./metadata/BUPT/equalized_metadata_gender.csv"), "name", "ethny")
    robustness_eval_dict["BFW"] =  (os.path.expanduser("./datasets/BFW/aligned_imgs"),os.path.expanduser("./metadata/BFW/ethny_metadata.csv"), "path", "ethny")
    robustness_eval_dict["weg_test"] = (os.path.expanduser("~/datasets/weg_test/imgs.tar"), os.path.expanduser("~/datasets/weg_test/metadata.csv"), "name", "ethnicity")   
    robustness_eval_dict["weg_val"] = (os.path.expanduser("~/datasets/weg_val/imgs.tar"), os.path.expanduser("~/datasets/weg_val/metadata.csv"), "name", "ethnicity")   
    
    for ethny_set in ethny_eval_dict.keys():
        print("dealing with ethnicity eval set:", ethny_set)
        extracted_folder_name = ethny_eval_dict[ethny_set][0].split("/")[-1]
        print("dealing with ethnicity folder:", ethny_set, "new_path will be :", os.path.join(data_path, ethny_set, extracted_folder_name))

        ethny_eval_dict[ethny_set] = (os.path.join(data_path, ethny_set, extracted_folder_name), ) + ethny_eval_dict[ethny_set][1:]

    for fr_set in robustness_eval_dict.keys():
        print("dealing with robustness eval set:", fr_set)
        extracted_folder_name = robustness_eval_dict[fr_set][0].split("/")[-1]
        print("dealing with robustness folder:", fr_set, "new_path will be :", os.path.join(data_path, fr_set, extracted_folder_name))

        robustness_eval_dict[fr_set] = (os.path.join(data_path, fr_set, extracted_folder_name), ) + robustness_eval_dict[fr_set][1:]
    for gender_set in gender_eval_dict.keys():
        print("dealing with gender eval set:", gender_set)
        extracted_folder_name = gender_eval_dict[gender_set][0].split("/")[-1]
        print("dealing with gender folder:", gender_set, "new_path will be :", os.path.join(data_path, gender_set, extracted_folder_name))
        gender_eval_dict[gender_set] = (os.path.join(data_path, gender_set, extracted_folder_name), ) + gender_eval_dict[gender_set][1:]
    return ethny_eval_dict, robustness_eval_dict, gender_eval_dict



def extract_dataset_embs_and_labels(model, device, transform, dataset_name, dataset_path, metadata, id_column, column_name, batch_size=256, num_workers=24, nb_ids=None, nb_imgs_per_id=None, tqdm_log=False):
    """
    Extract embeddings and labels from a dataset using a pre-trained model.
    INPUT:
    - model: The pre-trained model used for extracting embeddings. model(x) -> embs
    - device: The device to run the model on (e.g., "cuda" or "cpu").
    - transform: The transformation to apply to the images.
    - dataset_path: The path to the dataset.
    - metadata: The metadata associated with the dataset.
    - id_column: The column name for the image IDs.
    - column_name: The column name for the image paths.
    - batch_size: The batch size for the DataLoader.
    - num_workers: The number of workers for the DataLoader.
    - nb_ids: The number of unique IDs to process (optional).
    - nb_imgs_per_id: The number of images per ID to process (optional).
    """
    all_embeddings = []
    all_labels = []
    all_classes = []
    all_img_paths = []
    dataset = CustomDataset(dataset_name, dataset_path, metadata, column_name, id_column, transform=transform, nb_ids=nb_ids, nb_imgs_per_id=nb_imgs_per_id)
    print(f"Len dataset {dataset_name} is {len(dataset)}", flush=True)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    iterator = tqdm(dataloader, desc="Extracting embeddings") if tqdm_log else dataloader
    with torch.no_grad():
        for batch in iterator:
            images, labels, classes, img_paths = batch
            images = images.squeeze().to(device)
            embeddings = model(images)
            all_embeddings.append(embeddings.cpu())
            all_labels.extend(labels)
            all_classes.extend(classes)
            all_img_paths.extend(img_paths)
    all_embeddings = torch.cat(all_embeddings, dim=0).numpy()
    all_labels = np.array(all_labels)
    all_classes = np.array(all_classes)
    all_img_paths = np.array(all_img_paths)
    return all_embeddings, all_labels, all_classes, all_img_paths


def extract_dataset_embeddings(model, device, transform, dataset_path, batch_size=256, num_workers=24, tqdm_log=False):
    """
    Extract embeddings from a dataset using a pre-trained model.
    INPUT:
    - model: The pre-trained model used for extracting embeddings. model(x) -> embs
    - device: The device to run the model on (e.g., "cuda" or "cpu").
    - transform: The transformation to apply to the images.
    - dataset_path: The path to the dataset.
    - batch_size: The batch size for the DataLoader.
    - num_workers: The number of workers for the DataLoader.
    """
    all_embeddings = []
    all_img_paths = []
    dataset = ImageDataset(flatten_paths_recursively(dataset_path, output_absolute_path=True), transform=transform)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    iterator = tqdm(dataloader, desc="Extracting embeddings") if tqdm_log else dataloader
    with torch.no_grad():
        for batch in iterator:
            images, img_paths = batch
            images = images.to(device)
            embeddings = model(images)
            all_embeddings.append(embeddings.cpu())
            all_img_paths.extend(img_paths)
    all_embeddings = torch.cat(all_embeddings, dim=0).numpy()
    all_img_paths = np.array(all_img_paths)
    return all_embeddings, all_img_paths

def load_and_extract_eval_paths(eval_dict: dict, sets_to_consider):
    """
    Load and extract evaluation paths if necessary from the evaluation dictionary.
    Args:
        eval_dict (dict): A dictionary where keys are evaluation set names and values are tuples containing:
                          (source_path, metadata_path, id_column, column_name) : see the returned values of set_eval_dict function.
        extractor (MultiProcessCacheHandler): An instance of MultiProcessCacheHandler to handle extraction.
                                              set to None if no extraction is needed.
    Returns:
        dict: A dictionary mapping evaluation set names to their image paths.
    """
    eval_set_images_path_dict = {}
    for eval_set in sets_to_consider:
        print("extracting eval set:", eval_set)
        ### extract eval set images to cache
        if eval_set in eval_dict:
            eval_set_src = eval_dict[eval_set][0]
            print("eval set source:", eval_set_src)
            eval_set_images_path_dict[eval_set] = eval_set_src
        else:
            print(f'"{eval_set}" not in the evaluation set names')
    return eval_set_images_path_dict
