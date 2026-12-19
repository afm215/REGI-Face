from extractor_eval import train_model_and_infer_ethny, train_model_and_infer_gender
from utils import set_eval_dict, set_seed
# from own_utils.file import MultiProcessCacheHandler
from argparse import ArgumentParser
import os

arg_parser = ArgumentParser()
arg_parser.add_argument('--output_dir', type=str, default="debug", help='Directory to save the Inference results')
arg_parser.add_argument('--mode', type=str, default="ethny", help='Inference mode')
arg_parser.add_argument('--model_arch', type=str, default="adaface_ir_50", help='Model architecture to use for Inference')
arg_parser.add_argument('--weights_path', type=str, required=True, help='Path to the model weights')
arg_parser.add_argument("--inference_set_path",type=str, required=True, help="Path to the inference dataset.")
arg_parser.add_argument("--batch_size", type=int, default=64, help="Batch size for Inference.")
arg_parser.add_argument("--num_workers", type=int, default=8, help="Number of workers for data loading.")
arg_parser.add_argument("--nb_ids_train_sets", type=int, default=20000, help="Number of identities for training.")
arg_parser.add_argument("--train_dataset", type=str, default="BUPT_train", help="Training dataset to use.")
arg_parser.add_argument("--nb_imgs_per_id_train_sets", type=int, default=5, help="Number of images per identity for training. 0 means use all available images.")
arg_parser.add_argument("--svc_kernel", type=str, default="rbf", help="SVM kernel type.")
arg_parser.add_argument("--save_model", action='store_true', help="Whether to save the trained SVM model.")
arg_parser.add_argument("--svc_model_path", type=str, default=None, help="Path to a pre-trained SVC model. If provided, the model will be loaded instead of training a new one.")
arg_parser.add_argument("--label_encoder_path", type=str, default=None, help="Path to a pre-trained label encoder. Required if --svc_model_path is provided.")
arg_parser.add_argument("--svm_batch_size", type=int, default=1000, help="Batch size for SVM prediction.")
arg_parser.add_argument("--return_logits", action='store_true', help="Whether to return logits on top of predictions.")
arg_parser.add_argument("--use_prior", action='store_true', help="Whether to use class prior probabilities when computing logits for SVM prediction. Only applicable if --return_logits is set.")
arg_parser.add_argument("--class_weights", type=str, default=None, help="balanced or None. Whether to use balanced class weights for SVM training. If set to 'balanced', the class weights will be inversely proportional to the class frequencies in the training data.")

args = arg_parser.parse_args()
assert args.save_model is False or args.svc_model_path is None, "Cannot set both save_model to True and provide svc_model_path."
batch_size = args.batch_size
num_workers = args.num_workers
nb_ids_train = args.nb_ids_train_sets
nb_imgs_per_id_train = args.nb_imgs_per_id_train_sets
svc_kernel: str = args.svc_kernel
mode: str = args.mode
args.weights_path = os.path.expanduser(args.weights_path)
set_seed(42)
# cache_dir = get_cache_path()
if args.svc_model_path is None:
    print(f"Will run training with nb_ids_train: {nb_ids_train}, nb_imgs_per_id_train: {nb_imgs_per_id_train}", flush=True)

fv_eval_dict, ethny_eval_dict, robustness_dict, gender_eval_dict = None, None, None, None
if args.svc_model_path is None:
    ethny_eval_dict, robustness_dict, gender_eval_dict = set_eval_dict("./datasets")

os.makedirs(args.output_dir, exist_ok=True)
if mode == "ethny":
    class_weights = args.class_weights
    file_df, svc_model, label_encoder = train_model_and_infer_ethny(model_arch=args.model_arch, weights_path=args.weights_path,
                               inference_set_path=args.inference_set_path, ethny_eval_dict=ethny_eval_dict,
                               train_dataset=args.train_dataset, nb_ids_train_set=nb_ids_train, nb_imgs_per_id_train_set=nb_imgs_per_id_train,
                               svc_kernel=svc_kernel,class_weights=class_weights,
                               batch_size=batch_size, num_workers=num_workers, 
                               svc_model_path=args.svc_model_path, label_encoder_path=args.label_encoder_path, svm_batch_size=args.svm_batch_size, 
                               return_logits=args.return_logits, use_prior=args.use_prior)
elif mode == "gender":
    class_weights = args.class_weights
    file_df, svc_model, label_encoder = train_model_and_infer_gender(gender_eval_dict=gender_eval_dict, model_arch=args.model_arch, weights_path=args.weights_path,
                                  train_dataset=args.train_dataset,  inference_set_path=args.inference_set_path,
                                  batch_size=batch_size, num_workers=num_workers,
                                  class_weights=class_weights,
                                  nb_ids_train_set=nb_ids_train, nb_imgs_per_id_train_set=nb_imgs_per_id_train,
                                  svc_kernel=svc_kernel, svc_model_path=args.svc_model_path, label_encoder_path=args.label_encoder_path, svm_batch_size=args.svm_batch_size, 
                                  return_logits=args.return_logits, use_prior=args.use_prior)
else:
    raise ValueError(f"Unknown mode: {mode}. Supported modes are 'ethny' and 'gender'.")

file_df.to_csv(os.path.join(args.output_dir, f"inference_results_{mode}.csv"), index=False)

if args.save_model:
    import pickle
    svc_model_file = os.path.join(args.output_dir, f"svc_model_{mode}.pkl")
    label_encoder_file = os.path.join(args.output_dir, f"label_encoder_{mode}.pkl")
    with open(svc_model_file, 'wb') as f:
        pickle.dump(svc_model, f)
    with open(label_encoder_file, 'wb') as f:
        pickle.dump(label_encoder, f)
    print(f"SVC model saved to {svc_model_file}", flush=True)
    print(f"Label encoder saved to {label_encoder_file}", flush=True)
print("Inference done!", flush=True)
print("Results saved in ", args.output_dir, flush=True)
print("Exiting now.", flush=True)   
