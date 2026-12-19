import torch
from tqdm.notebook import tqdm
import gc

import pandas as pd

import os
from PIL import Image
from tqdm import tqdm
import numpy as np
from sklearn.svm import SVC, LinearSVC
import torch
from sklearn.preprocessing import LabelEncoder
from itertools import combinations


KERNEL_BATCH_THRESHOLD = 100000

def train_svc_on_embeddings(embeddings, labels, kernel="linear", C=1.0, class_weight=None, gamma_mode = "scale", infer_on_train=True, verbose=False):
    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(labels)
    num_class = len(label_encoder.classes_)
    svc = SVCWrapper(kernel=kernel, class_weight=class_weight, C=C, gamma_mode=gamma_mode, num_classes=num_class, verbose= verbose)
    svc.fit(embeddings, labels)
    if infer_on_train:
        predicted_labels = svc.predict(embeddings)
    else:
        predicted_labels = None
    return svc, label_encoder, predicted_labels, labels

def vmf_posterior_ovo(K: np.ndarray, clf: SVC, priors=None):
    """
    Compute P(c|z) via Wu et al. (2004) pairwise coupling of binary vMF posteriors.

    Parameters
    ----------
    K      : (n_samples, n_train) kernel matrix against ALL training points.
    clf    : trained sklearn SVC(kernel='rbf')
    priors : (n_classes,) class priors π_c. None = uniform.

    Returns
    -------
    probs  : (n_samples, n_classes) posterior probabilities P(c|z)
    """
    ### set clf.decision_function_shape to 'ovo' before calling this function to ensure correct dual_coef_ indexing
    if clf.decision_function_shape != 'ovo':
        clf.decision_function_shape = 'ovo'
    n_classes = len(clf.classes_)
    K = K[:, clf.support_]
    n_samples = K.shape[0]
    sv_start  = np.concatenate([[0], np.cumsum(clf.n_support_)])
    pairs     = list(combinations(range(n_classes), 2))

    if priors is None:
        priors = np.ones(n_classes) / n_classes
    priors = np.asarray(priors, dtype=float)
    assert np.isclose(priors.sum(), 1.0), "Priors must sum to 1."

    # ── Step 1: binary vMF posteriors for each OVO pair ──────────────────────
    # Indexing: class a positive in (a,b) → row b-1, value +alpha
    #           class b negative in (a,b) → row a,   value -alpha
    r = np.zeros((n_samples, n_classes, n_classes))
    for a, b in pairs:
        sv_a = slice(sv_start[a], sv_start[a+1])
        sv_b = slice(sv_start[b], sv_start[b+1])
        score_a =  K[:, sv_a] @ clf.dual_coef_[b-1, sv_a]   # > 0
        score_b = -K[:, sv_b] @ clf.dual_coef_[a,   sv_b]   # > 0
        denom       = priors[a] * score_a + priors[b] * score_b
        denom       = np.where(denom < 1e-12, 1e-12, denom)
        r[:, a, b]  = priors[a] * score_a / denom
        r[:, b, a]  = 1.0 - r[:, a, b]

    # ── Step 2: Wu et al. (2004) iterative pairwise coupling ─────────────────
    p = np.full((n_samples, n_classes), 1.0 / n_classes)
    for _ in range(200):
        p_new = np.zeros_like(p)
        for s in range(n_classes):
            inner = sum(
                r[:, t, s] / (r[:, s, t] * p[:, s] + r[:, t, s] * p[:, t] + 1e-12)
                for t in range(n_classes) if t != s
            )
            p_new[:, s] = 1.0 / ((n_classes - 1) * inner + 1e-12)
        p_new /= p_new.sum(axis=1, keepdims=True)
        if np.abs(p_new - p).max() < 1e-7:
            break
        p = p_new

    return p   # already sums to 1 — do NOT apply softmax

def vmf_posterior_corrected(K: np.ndarray, clf: SVC, priors=None):
    """
    Computes multi-class (and binary) vMF posterior probabilities from a
    pre-trained OvO SVC. Works correctly for both binary and multiclass.

    The intercept sign is determined from dual_coef_:
      - Multiclass OVO: class i has y=+1  → dual_coef_[k-1, sv_i] > 0 → use +b
      - Binary:         class 0 has y=-1  → dual_coef_[k-1, sv_i] < 0 → use -b

    Parameters
    ----------
    K      : (n_samples, n_train) kernel matrix.
             CRITICAL: Features used to build K MUST be L2-normalized.
    clf    : trained sklearn SVC(kernel='rbf', decision_function_shape='ovo')
    priors : (n_classes,) class priors, defaults to uniform.

    Returns
    -------
    P_final : (n_samples, n_classes) array of posterior probabilities.
    """
    n_samples = K.shape[0]
    n_classes = len(clf.classes_)

    # ── 1. Setup ──────────────────────────────────────────────────────────────
    uniform_priors = priors is None
    if uniform_priors:
        priors = np.ones(n_classes) / n_classes
    priors = np.asarray(priors, dtype=float)
    assert np.isclose(priors.sum(), 1.0), "Priors must sum to 1."

    K_sv     = K[:, clf.support_]
    sv_start = np.concatenate([[0], np.cumsum(clf.n_support_)])
    R        = np.zeros((n_samples, n_classes, n_classes))

    # ── 2. Pairwise Posterior Ratios ──────────────────────────────────────────
    for pair_idx, (i, k) in enumerate(combinations(range(n_classes), 2)):
        sv_idx_i = slice(sv_start[i], sv_start[i + 1])
        sv_idx_k = slice(sv_start[k], sv_start[k + 1])

        alpha_i = np.abs(clf.dual_coef_[k - 1, sv_idx_i])
        alpha_k = np.abs(clf.dual_coef_[i,     sv_idx_k])

        if alpha_i.sum() < 1e-12 or alpha_k.sum() < 1e-12:
            R[:, i, k] = 1.0
            R[:, k, i] = 1.0
            continue

        score_i = K_sv[:, sv_idx_i] @ alpha_i
        score_k = K_sv[:, sv_idx_k] @ alpha_k

        if uniform_priors:
            # ── sign_i: +1 if class i is positive (multiclass), -1 if negative (binary)
            # Multiclass OVO: class i (lower index) always has y=+1 → dual_coef_ > 0
            # Binary:         class 0 always has y=−1 → dual_coef_ < 0
            sign_i              = np.sign(clf.dual_coef_[k - 1, sv_idx_i].mean())
            log_posterior_ratio = score_i - score_k + sign_i * clf.intercept_[pair_idx]
        else:
            # Remove intercept (avoids implicit prior double-counting), add explicit prior
            log_posterior_ratio = (score_i - score_k) + np.log(priors[i] / (priors[k] + 1e-12))

        posterior_ratio = np.exp(log_posterior_ratio)
        R[:, i, k] = posterior_ratio
        R[:, k, i] = 1.0 / (posterior_ratio + 1e-12)

    for c in range(n_classes):
        R[:, c, c] = 1.0

    # ── 3. Collapse Ratios to Global Probabilities ────────────────────────────
    sum_ratios = R.sum(axis=1)
    P          = 1.0 / sum_ratios
    return P / P.sum(axis=1, keepdims=True)

def vmf_posterior(K: np.ndarray, clf: SVC, priors=None):
    """
    Computes multi-class vMF posterior probabilities from a pre-trained OvO SVC.
    
    Parameters
    ----------
    K      : (n_samples, n_train) kernel matrix. 
             CRITICAL: Features used to build K MUST be L2-normalized.
    clf    : trained sklearn SVC(kernel='rbf', decision_function_shape='ovo')
    priors : (n_classes,) class priors, defaults to uniform.
    
    Returns
    -------
    P_final : (n_samples, n_classes) array of posterior probabilities.
    """
    n_samples = K.shape[0]
    n_classes = len(clf.classes_)
    
    # ── 1. Setup and Priors ───────────────────────────────────────────────
    if priors is None:
        priors = np.ones(n_classes) / n_classes
    priors = np.asarray(priors, dtype=float)
    assert np.isclose(priors.sum(), 1.0), "Priors must sum to 1."

    K_sv = K[:, clf.support_]
    sv_start = np.concatenate([[0], np.cumsum(clf.n_support_)])
    
    # R[sample, i, k] will store the posterior ratio P(C_i|x) / P(C_k|x)
    R = np.zeros((n_samples, n_classes, n_classes))
    
    # ── 2. Compute Pairwise Posterior Ratios (The OvO Unpacking) ─────────
    for i in range(n_classes):
        for k in range(i + 1, n_classes):
            
            # Isolate support vectors for class i and class k
            sv_idx_i = slice(sv_start[i], sv_start[i + 1])
            sv_idx_k = slice(sv_start[k], sv_start[k + 1])
            
            K_i = K_sv[:, sv_idx_i]  
            K_k = K_sv[:, sv_idx_k]  
            
            # Extract the exact alpha weights for the (i vs k) boundary
            alpha_i = np.abs(clf.dual_coef_[k - 1, sv_idx_i])
            alpha_k = np.abs(clf.dual_coef_[i, sv_idx_k])
            
            beta_i = alpha_i.sum()
            beta_k = alpha_k.sum()
            
            # Fallback for degenerate boundaries (no support vectors)
            if beta_i < 1e-12 or beta_k < 1e-12:
                likelihood_ratio = np.ones(n_samples)
            else:
                # Normalize alphas to get vMF mixture weights
                w_i = alpha_i / beta_i
                w_k = alpha_k / beta_k
                
                # Compute generative densities: beta * p(z)
                density_i = beta_i * (K_i @ w_i)
                density_k = beta_k * (K_k @ w_k)
                
                # Likelihood ratio: p(x|C_i) / p(x|C_k)
                likelihood_ratio = density_i / (density_k + 1e-12)
            
            # Apply Bayes' Rule: Multiply by prior ratio to get posterior ratio
            posterior_ratio = likelihood_ratio * (priors[i] / (priors[k] + 1e-12))
            
            # Populate the symmetric matrix
            R[:, i, k] = posterior_ratio
            R[:, k, i] = 1.0 / (posterior_ratio + 1e-12)

    # Set the diagonal to 1.0 (since P(C_i|x) / P(C_i|x) = 1)
    for c in range(n_classes):
        R[:, c, c] = 1.0

    # ── 3. Collapse Ratios to Global Probabilities ────────────────────────
    # Summing over axis 1 ('i') gives: sum_i (P_i / P_k) = 1 / P_k
    sum_ratios = R.sum(axis=1)  
    
    # Invert to solve for P_k
    P = 1.0 / sum_ratios
    
    # Final L1 Normalization to correct for any minor OvO intransitivities
    P_final = P / P.sum(axis=1, keepdims=True)
    
    return P_final


def output_logits(kernel_matrix, model, kernel="linear", use_prior=False):
    if kernel == "linear" or not(use_prior):
        ### applying softmax to convert logits to probabilities
        logits = model.decision_function(kernel_matrix)
        if logits.ndim == 1:
            logits = np.stack([-logits, logits], axis=1)
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probabilities = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        return probabilities
    elif kernel in ["rbf", "mahalanobis"]:
       return vmf_posterior_corrected(kernel_matrix, model)
    else:
        raise ValueError(f"Unsupported kernel type: {kernel}. Cannot convert logits to probabilities.")
def compute_dot_product(X, Y):
    """
    Compute the dot_product X * Y^T batch wise to avoid memory issues.
    Inputs:
        X: torch array of shape (N, D)
        Y: torch array of shape (M, D)
    """
    import torch

    with torch.no_grad():
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32)
        if not isinstance(Y, torch.Tensor):
            Y = torch.tensor(Y, dtype=torch.float32)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        X = X.to(device)
        Y = Y.to(device)
        N, D = X.shape
        M = Y.shape[0]

        dot_product_matrix = torch.empty((N, M), dtype=torch.float32, device="cpu")

        batch_size = 10000  # Adjust batch size based on your GPU memory
        for i in tqdm(range(0, N, batch_size), desc="Computing dot products"):
            end_i = min(i + batch_size, N)
            X_batch = X[i:end_i]  # shape: [B1, D]
            dot_product_matrix[i:end_i] = torch.matmul(X_batch, Y.T).cpu() 


    return dot_product_matrix
def compute_self_mahalanobis_distances_batched(X, batch_size=32):

    with torch.no_grad():
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        X = X.to(device)
        N, D = X.shape

        cov = torch.cov(X.T) * 512
        eps = 1e-6
        cov += eps * torch.eye(D, device=device)
        cov_inv = torch.linalg.inv(cov)

        dist_matrix = torch.empty((N, N), dtype=torch.float32, device=device)

        for i in tqdm(range(0, N, batch_size),desc="Computing self-distances"):
            end_i = min(i + batch_size, N)
            X_i = X[i:end_i]  # shape: [B1, D]
            delta_i = X_i.unsqueeze(1) - X.unsqueeze(0)  # shape: [B1, N, D]
            mahal_sq = torch.einsum("bid,dd,bid->bi", delta_i, cov_inv, delta_i)  # [B1, N]
            dist_matrix[i:end_i] = mahal_sq

        dist_matrix = dist_matrix.cpu()
        print(torch.min(dist_matrix), torch.max(dist_matrix))
        dist_matrix = dist_matrix.clamp(min=0)

    return dist_matrix, cov_inv.cpu()

def compute_cross_mahalanobis_distances_batched(X1, X2, cov_inv, batch_size=32):
    import torch

    with torch.no_grad():
        # Convert to tensors if needed
        if not isinstance(X1, torch.Tensor):
            X1 = torch.tensor(X1, dtype=torch.float32)
        if not isinstance(X2, torch.Tensor):
            X2 = torch.tensor(X2, dtype=torch.float32)
        if not isinstance(cov_inv, torch.Tensor):
            cov_inv = torch.tensor(cov_inv, dtype=torch.float32)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        X1 = X1.to(device)
        X2 = X2.to(device)
        cov_inv = cov_inv.to(device)

        N1, D = X1.shape
        N2 = X2.shape[0]

        # Preallocate distance matrix
        dist_matrix = torch.empty((N1, N2), dtype=torch.float32, device=device)

        # Process X1 in batches
        for i in tqdm(range(0, N1, batch_size), desc="Computing distances"):
            end_i = min(i + batch_size, N1)
            X1_batch = X1[i:end_i]  # shape: [B1, D]
            deltas = X1_batch.unsqueeze(1) - X2.unsqueeze(0)  # [B1, N2, D]
            dists = torch.einsum("bid,dd,bid->bi", deltas, cov_inv, deltas)  # [B1, N2]
            dist_matrix[i:end_i] = dists

        dist_matrix = dist_matrix.cpu()
        print(torch.min(dist_matrix), torch.max(dist_matrix))
        dist_matrix = torch.clamp(dist_matrix, min=0.0)

    return dist_matrix

def compute_self_mahalanobis_distances(X):
    with torch.no_grad():
        if not isinstance(X, torch.Tensor):
            ### convert numpy array to torch tensor
            X = torch.tensor(X, dtype=torch.float32)
        X = X.to("cuda" if torch.cuda.is_available() else "cpu")
        deltas = X.unsqueeze(1) - X.unsqueeze(0)
        covariance_matrix = torch.cov(X.T)
        covariance_matrix_inv = torch.linalg.inv(covariance_matrix)
        cross_distances = torch.matmul(deltas, torch.matmul(covariance_matrix_inv, deltas.transpose(1, 2))).cpu()
    return cross_distances, covariance_matrix_inv

def compute_cross_mahalanobis_distances(X1, X2, cov_inv):
    with torch.no_grad():
        if not isinstance(X1, torch.Tensor):
            ### convert numpy array to torch tensor
            X1 = torch.tensor(X1, dtype=torch.float32)
        if not isinstance(X2, torch.Tensor):
            ### convert numpy array to torch tensor
            X2 = torch.tensor(X2, dtype=torch.float32)
        X1 = X1.to("cuda" if torch.cuda.is_available() else "cpu")
        X2 = X2.to("cuda" if torch.cuda.is_available() else "cpu")
        deltas = X1.unsqueeze(1) - X2.unsqueeze(0)
        print("delta shape is ", deltas.shape)
        cross_distances = torch.matmul(deltas, torch.matmul(cov_inv, deltas.transpose(1, 2))).cpu()
    return cross_distances

def compute_kernel_matrix(X, gamma="scale", kernel="rbf", verbose = True):
    """
    Args:
        X (torch.Tensor): A 2D tensor of shape (n_samples, n_features).
        gamma (float): The gamma parameter for the RBF kernel.
        kernel (str): The type of kernel to compute. Currently only "rbf" and "linear" is supported.
    Returns:
        torch.Tensor: A 2D tensor of shape (n_samples, n_samples)
                      containing the RBF kernel values.
    """
    import gc
    ## cleaning cuda memory
    gc.collect()
    torch.cuda.empty_cache()
    with torch.no_grad():
        if not isinstance(X, torch.Tensor):
            ### convert numpy array to torch tensor
            X = torch.tensor(X, dtype=torch.float32)
        X = X.to("cuda" if torch.cuda.is_available() else "cpu")
        if gamma == "scale":
            X_var = torch.var(X).item()
            gamma = 1.0 / (X.shape[1] * X_var)
        elif gamma == "auto":
            gamma = 1.0 / X.shape[1]
        else:
            try:
                gamma = float(gamma)
            except:
                pass
            assert isinstance(gamma,  float), "Gamma must be a number or 'scale'/'auto'."
        
        if verbose:
            print(f"\nStarting RBF kernel matrix computation on {X.device} with gamma={gamma}...")
        assert kernel in ["rbf", "linear", "mahalanobis"], "Kernel must be either 'rbf' or 'linear'."
        
        sq_norms = torch.sum(X**2, dim=1, keepdim=True).cpu()

        # assert torch.all(torch.abs(sq_norms - 1) < 1e-6), "Input features must be L2 normalized."
        if kernel == "mahalanobis":
            if verbose:
                print("Using Mahalanobis kernel, computing self distances...")
            ### correct gamma for mahalanobis kernel
            gamma =  1 # gamma * X_var
            sq_distances, covariance_matrix_inv = compute_self_mahalanobis_distances_batched(X) #compute_self_mahalanobis_distances(X)
            kernel_matrix = torch.exp(-gamma * sq_distances)
            if verbose:
                print(f"Kernel matrix computation finished. Shape: {kernel_matrix.shape}")
            return kernel_matrix.numpy(), gamma, covariance_matrix_inv

        if len(X) > KERNEL_BATCH_THRESHOLD:
            dot_products = compute_dot_product(X, X)
        else:
            dot_products = torch.matmul(X, X.T).cpu()
        if kernel == "linear":
            if verbose:
                print("Using linear kernel, returning dot product matrix.")
            return dot_products, None
        
        
        sq_distances = sq_norms + sq_norms.T - 2* dot_products
        # sq_distances_np = np.clip(sq_distances, a_min=0, a_max=None)
        sq_distances_np = torch.clamp(sq_distances, min=0)

        kernel_matrix = torch.exp(-gamma * sq_distances_np)

        if verbose:
            print(f"Kernel matrix computation finished. Shape: {kernel_matrix.shape}")
        return kernel_matrix.numpy(), gamma
def compute_kernel_matrix_cross(X1, X2, gamma=None,covariance_inv = None,  kernel="linear", degree = 3, verbose=True):
    """
    Computes the RBF kernel matrix between rows of two tensors X1 and X2 on GPU.
    K(x1_i, x2_j) = exp(-gamma * ||x1_i - x2_j||^2)

    Args:
        X1 (torch.Tensor): A 2D tensor of shape (n_samples1, n_features).
        X2 (torch.Tensor): A 2D tensor of shape (n_samples2, n_features).
        gamma (float): The gamma parameter for the RBF kernel.
    Returns:
        torch.Tensor: A 2D tensor of shape (n_samples1, n_samples2)
                      containing the RBF kernel values.
    """

    import gc
    ## cleaning cuda memory
    gc.collect()
    torch.cuda.empty_cache()
    with torch.no_grad():
        if not isinstance(X1, torch.Tensor):
            ### convert numpy array to torch tensor
            X1 = torch.tensor(X1, dtype=torch.float32)
        
        if not isinstance(X2, torch.Tensor):
            ### convert numpy array to torch tensor
            X2 = torch.tensor(X2, dtype=torch.float32)

        X1 = X1.to("cuda" if torch.cuda.is_available() else "cpu")
        X2 = X2.to("cuda" if torch.cuda.is_available() else "cpu")

        sq_norms1 = torch.sum(X1**2, dim=1, keepdim=True).cpu() # (n_samples1, 1)
        sq_norms2 = torch.sum(X2**2, dim=1, keepdim=False).cpu() # (n_samples2,) -> (1, n_samples2) after broadcasting for addition

        if len(X2) > KERNEL_BATCH_THRESHOLD:
            dot_products = compute_dot_product(X2, X1).T # (n_samples1, n_samples2)
        else:
            dot_products = torch.matmul(X1, X2.T).cpu() # (n_samples1, n_samples2)
        if kernel == "mahalanobis":
            if verbose:
                print("Using Mahalanobis kernel, computing cross distances...")
            if covariance_inv is None:
                raise ValueError("Covariance matrix must be provided for Mahalanobis kernel.")
            if gamma is None:
                raise ValueError("Gamma must be provided for Mahalanobis kernel.")
            sq_distances = compute_cross_mahalanobis_distances_batched(X1, X2, covariance_inv) #compute_cross_mahalanobis_distances(X1, X2, covariance_inv)
        if kernel == "linear":
            if verbose:
                print("Using linear kernel, returning dot product matrix.")
            return dot_products.numpy()
        assert gamma is not None, "Gamma must be provided for RBF kernel."

        # squared Euclidean distances: ||x1_i - x2_j||^2 = ||x1_i||^2 + ||x2_j||^2 - 2 * x1_i.T * x2_j
        if kernel == "poly":
            raise NotImplementedError("Polynomial kernel not implemented yet.")
            #kernel_matrix = 
        if kernel == "rbf" :
            sq_distances = (sq_norms1 + sq_norms2) - 2 * dot_products
            sq_distances = torch.clamp(sq_distances, min=0)
        

        kernel_matrix = torch.exp(-gamma * sq_distances)
        if verbose:
            print(f"Cross-kernel matrix computation finished. Shape: {kernel_matrix.shape}")
        return kernel_matrix.numpy()


class SVCWrapper:

    def __init__(self, kernel="linear", random_state=42, class_weight = None, degree = 3,C=1.0, standardize_feats = False,batch_size = 70000, sampler=None, gamma_mode = "scale", verbose=True):
        if kernel != "linearsvc":
            self.model = SVC(kernel="precomputed", random_state=random_state, max_iter=10000, class_weight = class_weight, C = C)
        else:
            self.model = LinearSVC(random_state=random_state, max_iter=10000, class_weight = class_weight,C=C)
        self.kernel = kernel
        self.gamma = None
        self.gamma_mode = gamma_mode
        self.covariance_matrix_inv = None
        self.degree = degree
        self.standardize_feats = standardize_feats
        self.scaler = None
        self.sampler_type = sampler
        self.sampler  = None
        self.C = C
        self.batch_size = batch_size
        self.verbose = verbose

    

    def predict(self, X_infer, return_logits=False, use_prior=False):
        if self.standardize_feats:
            X_infer = self.scaler.transform(X_infer)
        if self.sampler is not None:
            X_infer = self.sampler.transform(X_infer)
        if not hasattr(self, 'X_train'):
            raise ValueError("Model has not been fitted yet. Call 'fit' with training data first.")
        
        if len(X_infer) > self.batch_size:
            batch_size = self.batch_size
            all_preds = []
            if return_logits:
                all_logits = []
            for i in tqdm(range(0, len(X_infer), batch_size), desc="Predicting in batches"):
                gc.collect()
                end_i = min(i + batch_size, len(X_infer))
                X_batch = X_infer[i:end_i]
                kernel_matrix = compute_kernel_matrix_cross(X_batch, self.X_train, gamma=self.gamma, kernel=self.kernel, covariance_inv=self.covariance_matrix_inv, degree = self.degree, verbose=self.verbose)
                if return_logits:
                    # if self.model.decision_function_shape != "ovr":
                    #     self.model.decision_function_shape = "ovr"
                        
                    logits = output_logits(kernel_matrix, self.model, kernel=self.kernel, use_prior=use_prior)

                    preds = logits.argmax(axis=1)
                    all_logits.append(logits)
                else:
                    preds = self.model.predict(kernel_matrix)
                all_preds.extend(preds)
            if return_logits:
                return np.array(all_preds), np.concatenate(all_logits, axis=0)
            return np.array(all_preds)
        kernel_matrix = compute_kernel_matrix_cross(X_infer, self.X_train, gamma=self.gamma, kernel=self.kernel, covariance_inv=self.covariance_matrix_inv, degree = self.degree, verbose=self.verbose)
        
        if return_logits:
            logits = output_logits(kernel_matrix, self.model, kernel=self.kernel, use_prior=use_prior)
            preds = logits.argmax(axis=1)
            return preds, logits
        return self.model.predict(kernel_matrix)

    def fit(self, X, y, log = False):
        if self.verbose:
            print("training with C at ", self.C)
        if self.standardize_feats:
            from sklearn.preprocessing import StandardScaler
            self.scaler = StandardScaler()
            if self.verbose:
                print("Standardizing features...")
            X = self.scaler.fit_transform(X)
            if self.verbose:
                print("Features standardized.")
        if self.kernel == "linearsvc":
            self.model = LinearSVC(random_state=42, max_iter=10000, class_weight = None if self.class_weight is None else "balanced")
            self.model.fit(X, y)
            return
        self.X_train = X
        if self.verbose:
            print(f"Computing SVC kernel matrix {self.kernel} kernel...")
        if self.kernel == "mahalanobis":
            kernel_matrix, gamma, covariance_matrix_inv = compute_kernel_matrix(X, gamma=self.gamma_mode, kernel=self.kernel)
            if self.verbose:
                print(f"Kernel matrix computed with shape {kernel_matrix.shape} and gamma={gamma}.")
            self.covariance_matrix_inv = covariance_matrix_inv
        elif self.kernel == "poly":
            raise NotImplementedError("Polynomial kernel not implemented yet.")
        else:
            kernel_matrix, gamma = compute_kernel_matrix(X, kernel=self.kernel, gamma=self.gamma_mode)
            if self.verbose:
                print(f"Kernel matrix computed with shape {kernel_matrix.shape} and gamma={gamma}.")
        
        self.gamma = gamma
        gc.collect()
        self.model = self.model.fit(kernel_matrix, y)
        if self.verbose:
            print("SVC model fitted successfully.")

    def get_params(self, deep=True):
        return self.model.get_params(deep=deep)