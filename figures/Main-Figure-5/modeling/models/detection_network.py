#!/usr/bin/env python3
# =============================================================================
# detection_network_mtl_only.py
#
# Classification version of TL-MTL vs MTL:
#   - Simulates source/target multitask data
#   - Defines binary responses Y_k = 1{Y_k > C_k}
#   - Source tasks have different positive rates (2/3, 1/2, 1/4, 1/10)
#   - Target tasks have ~2/3 positive rate
#   - Compares:
#       (1) TL-MTL: pretrain MTL on source, transfer & fine-tune on target
#       (2) MTL   : MTL trained only on target
# =============================================================================

import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, regularizers

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['KERAS_BACKEND'] = 'tensorflow'
os.environ['TERM'] = 'dumb'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
os.environ['TF_DISABLE_PROGRESS_BAR'] = '1'

# Make TF deterministic & eager to avoid slot-shape bugs
tf.config.run_functions_eagerly(True)

# ---------------- Metrics ----------------
def misclass_rate(y_true, y_prob, thresh=0.5):
    """Per-task misclassification rate."""
    y_true = np.asarray(y_true, dtype=np.float32)
    y_prob = np.asarray(y_prob, dtype=np.float32)
    y_hat = (y_prob >= thresh).astype(np.float32)
    # mean over samples; result is vector (K,) for multi-task
    return np.mean(y_hat != y_true, axis=0)

# ---------------- Data generation ----------------
def simulate_source_target(
    h=0.3, seed=2025, p=10, K=4,
    nS_train=4000, nS_val=800,
    nT_train=2000, nT_val=400, nT_test=400,
    sigma=1.0, scales=(1, 5, 10, 15),
    source_censor_props=(2/3, 1/2, 1/4, 1/10),
    target_censor_prop=2/3,
):
    """Generate source/target data, then threshold continuous Y into binary labels.

    Source: task-specific censoring proportions:
        P(Y_k <= C_k^S) ~= source_censor_props[k]
    Target: same censoring proportion for all tasks:
        P(Y_k <= C_k^T) ~= target_censor_prop
    """
    rng = np.random.default_rng(seed)
    scales = np.asarray(scales, float)

    def f_shared(X):
        return np.sin(X[:, 0] + X[:, 1]) + np.log1p(X[:, 2] ** 2) + X[:, 3] * X[:, 4]

    def g_sh(z):
        return 1.0 * z + 0.2 * z ** 2

    def g_spec_S(z, k):
        if k == 0:
            return 1.2 * z + 0.2 * z ** 2 + 0.3 * np.sin(z)
        if k == 1:
            return -0.5 * z + 0.1 * z ** 3
        if k == 2:
            return 0.8 * np.tanh(z) + 0.5 * z
        return 0.2 * z ** 2 + 0.2 * np.sin(2 * z) + 0.4 * z

    def g_spec_T(z, k):
        if k == 0:
            return 1.1 * z + 0.25 * z ** 2 + 0.2 * np.sin(1.5 * z)
        if k == 1:
            return -0.6 * z + 0.08 * z ** 3 + 0.1 * np.sin(z)
        if k == 2:
            return 0.7 * np.tanh(1.2 * z) + 0.55 * z
        return 0.25 * z ** 2 + 0.15 * np.sin(2.2 * z) + 0.35 * z

    def gen(N, gspec):
        X = rng.normal(size=(N, p)).astype("float32")
        z = f_shared(X)
        Y = np.zeros((N, K), "float32")
        for k in range(K):
            mu = (1 - h) * g_sh(z) + h * gspec(z, k) + 0.5 * X[:, 5] + 0.5 * (X[:, 6] ** 2)
            Y[:, k] = (mu + rng.normal(scale=sigma, size=N)) * scales[k]
        return X, Y

    # Generate continuous outcomes
    XS_cont, YS_cont = gen(nS_train + nS_val, g_spec_S)
    XT_cont, YT_cont = gen(nT_train + nT_val + nT_test, g_spec_T)

    # --- Choose thresholds and binarize ---
    source_censor_props = np.asarray(source_censor_props, dtype=float)
    if len(source_censor_props) < K:
        # If K > len(source_censor_props), repeat pattern
        reps = int(np.ceil(K / len(source_censor_props)))
        source_censor_props = np.tile(source_censor_props, reps)[:K]
    elif len(source_censor_props) > K:
        source_censor_props = source_censor_props[:K]

    C_S = np.zeros(K, dtype=np.float32)
    C_T = np.zeros(K, dtype=np.float32)

    for k in range(K):
        # Source: task-specific censoring proportion
        qS = source_censor_props[k]
        C_S[k] = np.quantile(YS_cont[:, k], qS)
        # Target: same censoring proportion across tasks
        C_T[k] = np.quantile(YT_cont[:, k], target_censor_prop)

    # Binary labels: 1{Y > C_k}
    YS_bin = (YS_cont > C_S).astype("float32")
    YT_bin = (YT_cont > C_T).astype("float32")

    # --- Split into train / val / test exactly as before ---
    idxS = rng.permutation(len(XS_cont))
    XStr, YStr = XS_cont[idxS[:nS_train]], YS_bin[idxS[:nS_train]]
    XSva, YSva = XS_cont[idxS[nS_train:]], YS_bin[idxS[nS_train:]]

    idxT = rng.permutation(len(XT_cont))
    XTtr, YTtr = XT_cont[idxT[:nT_train]], YT_bin[idxT[:nT_train]]
    XTva, YTva = XT_cont[idxT[nT_train:nT_train + nT_val]], YT_bin[idxT[nT_train:nT_train + nT_val]]
    XTte, YTte = XT_cont[idxT[nT_train + nT_val:]], YT_bin[idxT[nT_train + nT_val:]]

    # (Optional) print actual positive rates to verify
    # print("Source positive rate (train):", YStr.mean(axis=0))
    # print("Target positive rate (train):", YTtr.mean(axis=0))

    return (XStr, YStr), (XSva, YSva), (XTtr, YTtr), (XTva, YTva), (XTte, YTte)

# ---------------- MTL model ----------------
def build_mtl_single_head(p, K=4, l2=5e-5, dropout=0.05, name="MTL_SingleHead"):
    inp = tf.keras.Input(shape=(p,), name="input")
    norm = layers.Normalization(name="norm")(inp)
    x = layers.Dense(
        256, activation="relu",
        kernel_regularizer=regularizers.l2(l2),
        name="L1"
    )(norm)
    x = layers.Dropout(dropout, name="D1")(x)
    x = layers.Dense(
        128, activation="relu",
        kernel_regularizer=regularizers.l2(l2),
        name="L2"
    )(x)
    x = layers.Dropout(dropout, name="D2")(x)
    x = layers.Dense(
        96, activation="relu",
        kernel_regularizer=regularizers.l2(l2),
        name="L3"
    )(x)
    x = layers.Dense(
        96, activation="relu",
        kernel_regularizer=regularizers.l2(l2),
        name="L4"
    )(x)
    x = layers.Dense(
        64, activation="relu",
        kernel_regularizer=regularizers.l2(l2),
        name="L5"
    )(x)
    # Multi-task binary outputs: probabilities P(Y_k=1 | X)
    out = layers.Dense(K, activation="sigmoid", name="HEAD")(x)
    model = tf.keras.Model(inp, out, name=name)
    model.build((None, p))
    return model

# ---------------- Utils ----------------
def _safe_batch_size(n):
    return int(max(8, min(128, n // 16 or 8)))

def copy_and_freeze_shared_layers_single_head(src, tgt, n_freeze=2):
    for lname in ["L1", "L2", "L3", "L4", "L5"]:
        tgt.get_layer(lname).set_weights(src.get_layer(lname).get_weights())
    for lname in ["L1", "L2", "L3", "L4", "L5"][:max(0, n_freeze)]:
        tgt.get_layer(lname).trainable = False
    return tgt

# ---------------- Train helper ----------------
def train_mtl_single_head(Xtr, Ytr, Xva, Yva, lr=5e-4, verbose=0):
    tf.keras.backend.clear_session()
    Xtr = np.asarray(Xtr, dtype=np.float32)
    Xva = np.asarray(Xva, dtype=np.float32)
    Ytr = np.asarray(Ytr, dtype=np.float32)
    Yva = np.asarray(Yva, dtype=np.float32)

    assert Ytr.ndim == 2 and Yva.ndim == 2 and Ytr.shape[1] == Yva.shape[1] > 0,         f"Bad Y shapes: {Ytr.shape}, {Yva.shape}"

    K = Ytr.shape[1]
    model = build_mtl_single_head(Xtr.shape[1], K=K)
    model.get_layer("norm").adapt(Xtr)
    _ = model(np.zeros((1, Xtr.shape[1]), dtype=np.float32), training=False)

    opt = tf.keras.optimizers.Adam(lr, clipnorm=1.0)
    model.compile(
        optimizer=opt,
        loss="binary_crossentropy",
        run_eagerly=True,
        steps_per_execution=1,
    )

    if verbose:
        print("MTL train shapes:", Xtr.shape, Ytr.shape, "val:", Xva.shape, Yva.shape)
        model.summary()

    bs = _safe_batch_size(len(Xtr))
    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )
    model.fit(
        Xtr, Ytr,
        validation_data=(Xva, Yva),
        epochs=60,
        batch_size=bs,
        callbacks=[es],
        verbose=0,
    )
    return model

# ---------------- One repetition ----------------
def run_one(seed, h, n_freeze=2, verbose=0):
    tf.keras.utils.set_random_seed(seed)
    (XStr, YStr), (XSva, YSva), (XTtr, YTtr), (XTva, YTva), (XTte, YTte) =         simulate_source_target(h=h, seed=seed)


    # (A) TL-MTL: pretrain on source, transfer, fine-tune on target
    src = train_mtl_single_head(XStr, YStr, XSva, YSva, verbose=0)

    tgt = build_mtl_single_head(XTtr.shape[1], K=YTtr.shape[1])
    tgt.get_layer("norm").adapt(XTtr)
    _ = tgt(np.zeros((1, XTtr.shape[1]), dtype=np.float32), training=False)
    tgt = copy_and_freeze_shared_layers_single_head(src, tgt, n_freeze=n_freeze)

    assert any(v.trainable for v in tgt.trainable_variables),         "No trainable variables in TL-MTL target model."

    tgt.compile(
        optimizer=tf.keras.optimizers.Adam(5e-4, clipnorm=1.0),
        loss="binary_crossentropy",
        run_eagerly=True,
        steps_per_execution=1,
    )
    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )
    bs = _safe_batch_size(len(XTtr))
    tgt.fit(
        XTtr, YTtr,
        validation_data=(XTva, YTva),
        epochs=60,
        batch_size=bs,
        callbacks=[es],
        verbose=0,
    )
    Yprob_TL = tgt.predict(XTte, verbose=0)
    err_TL = misclass_rate(YTte, Yprob_TL)   # vector length K
    tf.keras.backend.clear_session()
    del src

    # (B) MTL target-only
    mtl0 = train_mtl_single_head(XTtr, YTtr, XTva, YTva, verbose=0)
    Yprob_MTL = mtl0.predict(XTte, verbose=0)
    err_MTL = misclass_rate(YTte, Yprob_MTL)
    tf.keras.backend.clear_session()
    del mtl0

    return (
        np.array(err_TL),
        np.array(err_MTL),
    )

# ---------------- Main ----------------
def summarize(mat):
    A = np.asarray(mat, float)
    mean = A.mean(0)
    sd = A.std(0, ddof=1) if A.shape[0] > 1 else np.zeros_like(mean)
    se = sd / np.sqrt(max(1, A.shape[0]))
    return mean, sd, se

def parse_hetero_list(s):
    if not s:
        return [0.1, 0.2, 0.3, 0.4, 0.5]
    return [float(x) for x in s.split(",")]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--R", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--hetero_list", type=str, default="0.3")
    parser.add_argument("--freeze", type=int, default=3)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--verbose", type=int, default=1)
    args = parser.parse_args()

    if not args.gpu:
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass

    hs = parse_hetero_list(args.hetero_list)
    print(f"TL-MTL vs MTL (classification, multitask only) | R={args.R} | "
          f"seed={args.seed} | freeze={args.freeze}")
    print(f"Heterogeneity: {hs}\n")

    for h in hs:
        all_tl_err = []
        all_mtl_err = []

        for r in range(args.R):
            err_TL, err_MTL = run_one(args.seed + r, h, args.freeze, args.verbose)
            all_tl_err.append(err_TL)
            all_mtl_err.append(err_MTL)
            print(f"  h={h:.2f} rep {r + 1}/{args.R}", flush=True)

        m_tl_err, _, se_tl_err = summarize(all_tl_err)
        m_mtl_err, _, se_mtl_err = summarize(all_mtl_err)

        K = len(m_tl_err)
        print(f"\n=== Target Test (h={h:.2f}) ===")
        print("Task | ERR_TL-MTL ±SE | ERR_MTL ±SE")
        for k in range(K):
            print(
                f" T{k+1}: "
                f"{m_tl_err[k]:.3f}±{se_tl_err[k]:.3f}, "
                f"{m_mtl_err[k]:.3f}±{se_mtl_err[k]:.3f}"
            )
