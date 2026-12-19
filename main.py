from extractor_eval import eval_ethny_perf, eval_gender_perf
from utils import set_eval_dict, set_seed
import argparse
import os
from argparse import ArgumentParser

arg_parser = ArgumentParser()
# arg_parser.add_argument('--eval_dict_path', type=str, default=None, help='Path to the evaluation dictionary')
arg_parser.add_argument('--output_dir', type=str, default="debug", help='Directory to save the evaluation results')
arg_parser.add_argument('--model_arch', type=str, default="adaface_ir_50", help='Model architecture to use for evaluation')
arg_parser.add_argument('--weights_path', type=str, required=True, help='Path to the model weights')
arg_parser.add_argument("--val_dataset_list",type=str, default = "RFW,BFW", help="Comma separated list of validation datasets to evaluate on.")
arg_parser.add_argument("--exp_id", type=int, default=0, help="configuraition to run")
arg_parser.add_argument("--eval_type", type=str, default="all", help="Type of evaluation to perform: 'fv' for face verification, 'ethny_prediction' for ethny classification, 'robustness' for robustness evaluation, 'all' for all.")
arg_parser.add_argument("--batch_size", type=int, default=64, help="Batch size for evaluation.")
arg_parser.add_argument("--num_workers", type=int, default=8, help="Number of workers for data loading.")
arg_parser.add_argument("--max_imgs_threshold", type=int, default=100000, help="Maximum number of images for filtering configurations.")
arg_parser.add_argument("--train_dataset", type=str, default="weg_train", help="Training dataset to use.")
arg_parser.add_argument("--min_imgs_threshold", type=int, default=0, help="Minimum number of images for filtering configurations.")
arg_parser.add_argument("--svc_kernel", type=str, default="rbf", help="SVM kernel type.")

args = arg_parser.parse_args()

batch_size = args.batch_size
num_workers = args.num_workers

seed = 42
set_seed(seed)


nb_ids_train_sets: [int] = [500,1000,2000,5000,10000,20000]
nb_imgs_per_id_train_sets: [int] = [1,2, 5,10, 15, 20, 40]

configs_list = [(nb_ids_train_sets[i], nb_imgs_per_id_train_sets[j]) for i in range(len(nb_ids_train_sets)) for j in range(len(nb_imgs_per_id_train_sets))]
MAX_IMGS_THRESHOLD = args.max_imgs_threshold
MIN_IMGS_THRESHOLD = args.min_imgs_threshold 
print("Filtering List of Configs to have less than ", MAX_IMGS_THRESHOLD, " images")
if MAX_IMGS_THRESHOLD > 0:
    configs_list = list(filter(lambda x: x[0]*x[1] <= MAX_IMGS_THRESHOLD, configs_list))
if MIN_IMGS_THRESHOLD > 0:
    configs_list = list(filter(lambda x: x[0]*x[1] > MIN_IMGS_THRESHOLD, configs_list))
tot_nb_configs = len(configs_list)
config_id = args.exp_id % tot_nb_configs
nb_ids_train = configs_list[config_id][0]
nb_imgs_per_id_train = configs_list[config_id][1]
print("total nb of configs is ", tot_nb_configs, flush=True)
print(f"running config id {args.exp_id} with nb_ids_train: {nb_ids_train}, nb_imgs_per_id_train: {nb_imgs_per_id_train}", flush=True)
print("Ordered list of configs is : ", configs_list, flush=True)

train_dataset: str = args.train_dataset
val_dataset_list = [elt.strip() for elt in args.val_dataset_list.split(",")]
svc_kernel: str = args.svc_kernel

cache_dir = "./datasets/"
os.makedirs(args.output_dir, exist_ok=True)
print("found cache path: ", cache_dir, flush=True)


ethny_eval_dict, robustness_dict, gender_eval_dict = set_eval_dict(cache_dir)
print("found ethnicity eval sets: ", ethny_eval_dict, flush=True)
print("found robustness eval sets: ", robustness_dict, flush=True)
print("found gender eval sets: ", gender_eval_dict, flush=True)

if args.eval_type == "ethny_prediction" or args.eval_type == "robustness" or args.eval_type == "all":
    if args.eval_type == "ethny_prediction":
        robustness_dict = None
    check_ethny, check_robustness = eval_ethny_perf(output_folder=args.output_dir, ethny_eval_dict=ethny_eval_dict, model_arch=args.model_arch, weights_path=args.weights_path,
                            val_dataset_list=val_dataset_list, train_dataset=train_dataset, batch_size=batch_size, num_workers=num_workers,
                            nb_ids_train_set=nb_ids_train, nb_imgs_per_id_train_set=nb_imgs_per_id_train,
                            svc_kernel=svc_kernel, robustness_dict=robustness_dict, no_ethny_eval = (args.eval_type == "robustness"))
    if args.eval_type == "ethny_prediction":
        check_ethny.to_csv(os.path.join(args.output_dir, f"check_ethny_{args.exp_id}.csv"))
    if args.eval_type == "robustness":
        check_robustness.to_csv(os.path.join(args.output_dir, f"check_robustness_{args.exp_id}.csv"))
    if args.eval_type == "all":
        check_ethny.to_csv(os.path.join(args.output_dir, f"check_ethny_{args.exp_id}.csv"))
        if check_robustness is not None:
            check_robustness.to_csv(os.path.join(args.output_dir, f"check_robustness_{args.exp_id}.csv"))

if args.eval_type == "gender_prediction" or args.eval_type == "gender_robustness" or args.eval_type == "all_gender":
    if args.eval_type == "gender_prediction":
        robustness_dict = None
    check_gender, check_robustness = eval_gender_perf(output_folder=args.output_dir, gender_eval_dict=gender_eval_dict, model_arch=args.model_arch, weights_path=args.weights_path,
                            val_dataset_list=val_dataset_list, train_dataset=train_dataset, batch_size=batch_size, num_workers=num_workers,
                            nb_ids_train_set=nb_ids_train, nb_imgs_per_id_train_set=nb_imgs_per_id_train,
                            svc_kernel=svc_kernel, robustness_dict=robustness_dict, no_gender_eval = (args.eval_type == "robustness"))
    if args.eval_type == "gender_prediction":
        check_gender.to_csv(os.path.join(args.output_dir, f"check_gender_{args.exp_id}.csv"))
    if args.eval_type == "gender_robustness":
        check_robustness.to_csv(os.path.join(args.output_dir, f"check_robustness_{args.exp_id}.csv"))
    if args.eval_type == "all_gender":
        check_gender.to_csv(os.path.join(args.output_dir, f"check_gender_{args.exp_id}.csv"))
        check_robustness.to_csv(os.path.join(args.output_dir, f"check_robustness_{args.exp_id}.csv"))