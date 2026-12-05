#!/Users/jileilin/Library/spyder-6/envs/spyder-runtime/bin/python
# =============================================================================
# quantile_network.py  — TL-MTL, MTL, TL-STL, STL (stability hardened)
# =============================================================================

import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, regularizers

# Make TF deterministic & eager to avoid slot-shape bugs
tf.config.run_functions_eagerly(True)

# ---------------- Metrics ----------------
def rmse(y, yhat): 
    return float(np.sqrt(np.mean((y - yhat) ** 2)))

def mae(y, yhat): 
    return float(np.mean(np.abs(y - yhat)))

# ---------------- Data generation ----------------
def simulate_source_target(
    h=0.3, seed=2025, p=10, K=4,
    nS_train=4000, nS_val=800,
    nT_train=2000, nT_val=400, nT_test=400,
    sigma=1.0, scales=(1, 5, 10, 15)
):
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

    # Source
    XS, YS = gen(nS_train + nS_val, g_spec_S)
    idxS = rng.permutation(len(XS))
    XStr, YStr = XS[idxS[:nS_train]], YS[idxS[:nS_train]]
    XSva, YSva = XS[idxS[nS_train:]], YS[idxS[nS_train:]]

    # Target
    XT, YT = gen(nT_train + nT_val + nT_test, g_spec_T)
    idxT = rng.permutation(len(XT))
    XTtr, YTtr = XT[idxT[:nT_train]], YT[idxT[:nT_train]]
    XTva, YTva = XT[idxT[nT_train:nT_train + nT_val]], YT[idxT[nT_train:nT_train + nT_val]]
    XTte, YTte = XT[idxT[nT_train + nT_val:]], YT[idxT[nT_train + nT_val:]]

    return (XStr, YStr), (XSva, YSva), (XTtr, YTtr), (XTva, YTva), (XTte, YTte)

# ---------------- Loss (pinball τ=0.5) ----------------
def pinball_tau05_vector():
    tau = tf.constant(0.5, tf.float32)

    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        e = y_true - y_pred  # shape (batch, K) or (batch, 1)
        return tf.reduce_mean(tf.maximum(tau * e, (tau - 1.0) * e))

    return loss

# ---------------- Models ----------------
def build_mtl_single_head(p, K=4, l2=5e-5, dropout=0.05, name="MTL_SingleHead"):
    inp = tf.keras.Input(shape=(p,), name="input")
    norm = layers.Normalization(name="norm")(inp)
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(l2),
                     name="L1")(norm)
    x = layers.Dropout(dropout, name="D1")(x)
    x = layers.Dense(128, activation="relu",
                     kernel_regularizer=regularizers.l2(l2),
                     name="L2")(x)
    x = layers.Dropout(dropout, name="D2")(x)
    x = layers.Dense(96, activation="relu",
                     kernel_regularizer=regularizers.l2(l2),
                     name="L3")(x)
    x = layers.Dense(96, activation="relu",
                     kernel_regularizer=regularizers.l2(l2),
                     name="L4")(x)
    x = layers.Dense(64, activation="relu",
                     kernel_regularizer=regularizers.l2(l2),
                     name="L5")(x)
    out = layers.Dense(K, activation="linear", name="HEAD")(x)
    model = tf.keras.Model(inp, out, name=name)
    model.build((None, p))
    return model

def build_stl_model(p, l2=5e-5, dropout=0.05):
    inp = tf.keras.Input(shape=(p,), name="input")
    norm = layers.Normalization(name="norm")(inp)
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(l2),
                     name="S1")(norm)
    x = layers.Dropout(dropout, name="SD1")(x)
    x = layers.Dense(128, activation="relu",
                     kernel_regularizer=regularizers.l2(l2),
                     name="S2")(x)
    x = layers.Dropout(dropout, name="SD2")(x)
    x = layers.Dense(96, activation="relu",
                     kernel_regularizer=regularizers.l2(l2),
                     name="S3")(x)
    x = layers.Dense(64, activation="relu",
                     kernel_regularizer=regularizers.l2(l2),
                     name="S4")(x)
    x = layers.Dense(32, activation="relu",
                     kernel_regularizer=regularizers.l2(l2),
                     name="S5")(x)
    out = layers.Dense(1, activation="linear", name="SHEAD")(x)
    model = tf.keras.Model(inp, out, name="STL")
    model.build((None, p))
    return model

# ---------------- Utils ----------------
def standardizer_from_train(Ytr):
    mu = Ytr.mean(axis=0)
    sd = Ytr.std(axis=0, ddof=0)
    sd = np.where(sd < 1e-8, 1.0, sd)

    def fwd(Y):
        return (Y - mu) / sd

    def inv(Z):
        return Z * sd + mu

    return fwd, inv, mu, sd

def copy_and_freeze_shared_layers_single_head(src, tgt, n_freeze=2):
    for lname in ["L1", "L2", "L3", "L4", "L5"]:
        tgt.get_layer(lname).set_weights(src.get_layer(lname).get_weights())
    for lname in ["L1", "L2", "L3", "L4", "L5"][:max(0, n_freeze)]:
        tgt.get_layer(lname).trainable = False
    return tgt

def copy_and_freeze_stl_layers(src, tgt, n_freeze=2):
    for lname in ["S1", "S2", "S3", "S4", "S5"]:
        tgt.get_layer(lname).set_weights(src.get_layer(lname).get_weights())
    for lname in ["S1", "S2", "S3", "S4", "S5"][:max(0, n_freeze)]:
        tgt.get_layer(lname).trainable = False
    return tgt

# ---------------- Train helpers ----------------
def _ensure_2d_float32(a):
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return a

def _safe_batch_size(n):
    return int(max(8, min(128, n // 16 or 8)))

def train_mtl_single_head(Xtr, Ytr_s, Xva, Yva_s, lr=5e-4, verbose=0):
    tf.keras.backend.clear_session()
    Xtr = np.asarray(Xtr, dtype=np.float32)
    Xva = np.asarray(Xva, dtype=np.float32)
    Ytr_s = np.asarray(Ytr_s, dtype=np.float32)
    Yva_s = np.asarray(Yva_s, dtype=np.float32)

    assert Ytr_s.ndim == 2 and Yva_s.ndim == 2 and Ytr_s.shape[1] == Yva_s.shape[1] > 0, \
        f"Bad Y shapes: {Ytr_s.shape}, {Yva_s.shape}"

    K = Ytr_s.shape[1]
    model = build_mtl_single_head(Xtr.shape[1], K=K)
    model.get_layer("norm").adapt(Xtr)
    _ = model(np.zeros((1, Xtr.shape[1]), dtype=np.float32), training=False)

    opt = tf.keras.optimizers.Adam(lr, clipnorm=1.0)
    model.compile(optimizer=opt,
                  loss=pinball_tau05_vector(),
                  run_eagerly=True,
                  steps_per_execution=1)

    if verbose:
        print("MTL train shapes:", Xtr.shape, Ytr_s.shape, "val:", Xva.shape, Yva_s.shape)
        model.summary()

    bs = _safe_batch_size(len(Xtr))
    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )
    model.fit(
        Xtr, Ytr_s,
        validation_data=(Xva, Yva_s),
        epochs=60,
        batch_size=bs,
        callbacks=[es],
        verbose=verbose,
    )
    return model

def train_stl(Xtr, ytr_s, Xva, yva_s, lr=5e-4, verbose=0):
    tf.keras.backend.clear_session()
    Xtr = np.asarray(Xtr, dtype=np.float32)
    Xva = np.asarray(Xva, dtype=np.float32)
    ytr_s = _ensure_2d_float32(ytr_s)
    yva_s = _ensure_2d_float32(yva_s)

    assert ytr_s.ndim == 2 and ytr_s.shape[1] == 1, f"ytr_s shape bad: {ytr_s.shape}"
    assert yva_s.ndim == 2 and yva_s.shape[1] == 1, f"yva_s shape bad: {yva_s.shape}"
    assert Xtr.shape[0] == ytr_s.shape[0] and Xva.shape[0] == yva_s.shape[0], \
        "Mismatched sample sizes for X and y."

    model = build_stl_model(Xtr.shape[1])
    model.get_layer("norm").adapt(Xtr)
    _ = model(np.zeros((1, Xtr.shape[1]), dtype=np.float32), training=False)

    opt = tf.keras.optimizers.Adam(lr, clipnorm=1.0)
    model.compile(optimizer=opt,
                  loss=pinball_tau05_vector(),
                  run_eagerly=True,
                  steps_per_execution=1)

    if verbose:
        print("STL train shapes:", Xtr.shape, ytr_s.shape, "val:", Xva.shape, yva_s.shape)
        model.summary()

    bs = _safe_batch_size(len(Xtr))
    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )
    model.fit(
        Xtr, ytr_s,
        validation_data=(Xva, yva_s),
        epochs=60,
        batch_size=bs,
        callbacks=[es],
        verbose=verbose,
    )
    return model

# ---------------- One repetition ----------------
def run_one(seed, h, n_freeze=2, verbose=0):
    tf.keras.utils.set_random_seed(seed)
    (XStr, YStr), (XSva, YSva), (XTtr, YTtr), (XTva, YTva), (XTte, YTte) = simulate_source_target(
        h=h, seed=seed
    )

    # Standardize per-dataset per-task (train only)
    S_fwd, _, _, _ = standardizer_from_train(YStr)
    YStr_s = S_fwd(YStr).astype("float32")
    YSva_s = S_fwd(YSva).astype("float32")
    T_fwd, T_inv, T_mu, T_sd = standardizer_from_train(YTtr)
    YTtr_s = T_fwd(YTtr).astype("float32")
    YTva_s = T_fwd(YTva).astype("float32")

    # (A) TL-MTL
    src = train_mtl_single_head(XStr, YStr_s, XSva, YSva_s, verbose=verbose)
    tgt = build_mtl_single_head(XTtr.shape[1], K=YTtr.shape[1])
    tgt.get_layer("norm").adapt(XTtr)
    _ = tgt(np.zeros((1, XTtr.shape[1]), dtype=np.float32), training=False)
    tgt = copy_and_freeze_shared_layers_single_head(src, tgt, n_freeze=n_freeze)

    assert any(v.trainable for v in tgt.trainable_variables), \
        "No trainable variables in TL-MTL target model."

    tgt.compile(
        optimizer=tf.keras.optimizers.Adam(5e-4, clipnorm=1.0),
        loss=pinball_tau05_vector(),
        run_eagerly=True,
        steps_per_execution=1,
    )
    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )
    bs = _safe_batch_size(len(XTtr))
    tgt.fit(
        XTtr, YTtr_s,
        validation_data=(XTva, YTva_s),
        epochs=60,
        batch_size=bs,
        callbacks=[es],
        verbose=verbose,
    )
    Yhat_TL = T_inv(tgt.predict(XTte, verbose=0))
    rmse_TL = [rmse(YTte[:, k], Yhat_TL[:, k]) for k in range(YTte.shape[1])]
    mae_TL = [mae(YTte[:, k], Yhat_TL[:, k]) for k in range(YTte.shape[1])]
    tf.keras.backend.clear_session()
    del src

    # (B) MTL target-only
    mtl0 = train_mtl_single_head(XTtr, YTtr_s, XTva, YTva_s, verbose=verbose)
    Yhat_MTL = T_inv(mtl0.predict(XTte, verbose=0))
    rmse_MTL = [rmse(YTte[:, k], Yhat_MTL[:, k]) for k in range(YTte.shape[1])]
    mae_MTL = [mae(YTte[:, k], Yhat_MTL[:, k]) for k in range(YTte.shape[1])]
    tf.keras.backend.clear_session()
    del mtl0

    # (C) TL-STL
    rmse_TLSTL, mae_TLSTL = [], []
    for k in range(YTtr.shape[1]):
        stl_src = train_stl(XStr, YStr_s[:, [k]], XSva, YSva_s[:, [k]], verbose=verbose)

        stl_tgt = build_stl_model(XTtr.shape[1])
        stl_tgt.get_layer("norm").adapt(XTtr)
        _ = stl_tgt(np.zeros((1, XTtr.shape[1]), dtype=np.float32), training=False)
        stl_tgt = copy_and_freeze_stl_layers(stl_src, stl_tgt, n_freeze=n_freeze)

        assert any(v.trainable for v in stl_tgt.trainable_variables), \
            "No trainable vars in TL-STL target model."

        stl_tgt.compile(
            optimizer=tf.keras.optimizers.Adam(5e-4, clipnorm=1.0),
            loss=pinball_tau05_vector(),
            run_eagerly=True,
            steps_per_execution=1,
        )
        es2 = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        )
        bs = _safe_batch_size(len(XTtr))
        stl_tgt.fit(
            XTtr, YTtr_s[:, [k]],
            validation_data=(XTva, YTva_s[:, [k]]),
            epochs=60,
            batch_size=bs,
            callbacks=[es2],
            verbose=verbose,
        )
        yhat_s = stl_tgt.predict(XTte, verbose=0).reshape(-1)
        yhat = yhat_s * T_sd[k] + T_mu[k]
        rmse_TLSTL.append(rmse(YTte[:, k], yhat))
        mae_TLSTL.append(mae(YTte[:, k], yhat))
        tf.keras.backend.clear_session()
        del stl_src, stl_tgt

    # (D) STL baselines
    rmse_STL, mae_STL = [], []
    for k in range(YTtr.shape[1]):
        stl = build_stl_model(XTtr.shape[1])
        stl.get_layer("norm").adapt(XTtr)
        _ = stl(np.zeros((1, XTtr.shape[1]), dtype=np.float32), training=False)
        stl.compile(
            optimizer=tf.keras.optimizers.Adam(5e-4, clipnorm=1.0),
            loss=pinball_tau05_vector(),
            run_eagerly=True,
            steps_per_execution=1,
        )
        es3 = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        )
        bs = _safe_batch_size(len(XTtr))
        stl.fit(
            XTtr, YTtr_s[:, [k]],
            validation_data=(XTva, YTva_s[:, [k]]),
            epochs=60,
            batch_size=bs,
            callbacks=[es3],
            verbose=verbose,
        )
        yhat_s = stl.predict(XTte, verbose=0).reshape(-1)
        yhat = yhat_s * T_sd[k] + T_mu[k]
        rmse_STL.append(rmse(YTte[:, k], yhat))
        mae_STL.append(mae(YTte[:, k], yhat))
        tf.keras.backend.clear_session()
        del stl

    return (
        np.array(rmse_TL), np.array(mae_TL),
        np.array(rmse_MTL), np.array(mae_MTL),
        np.array(rmse_TLSTL), np.array(mae_TLSTL),
        np.array(rmse_STL), np.array(mae_STL),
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
    parser.add_argument("--R", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--hetero_list", type=str, default="0.1,0.2,0.3,0.4,0.5")
    parser.add_argument("--freeze", type=int, default=3)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--verbose", type=int, default=0)
    args = parser.parse_args()

    if not args.gpu:
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass

    hs = parse_hetero_list(args.hetero_list)
    print(f"TL-MTL & TL-STL vs MTL/STL | R={args.R} | seed={args.seed} | freeze={args.freeze}")
    print(f"Heterogeneity: {hs}\n")

    for h in hs:
        all_tl_rm, all_tl_ma = [], []
        all_mtl_rm, all_mtl_ma = [], []
        all_tlstl_rm, all_tlstl_ma = [], []
        all_stl_rm, all_stl_ma = [], []

        for r in range(args.R):
            (
                rm_TL, ma_TL,
                rm_MTL, ma_MTL,
                rm_TLSTL, ma_TLSTL,
                rm_STL, ma_STL,
            ) = run_one(args.seed + r, h, args.freeze, args.verbose)

            all_tl_rm.append(rm_TL)
            all_tl_ma.append(ma_TL)
            all_mtl_rm.append(rm_MTL)
            all_mtl_ma.append(ma_MTL)
            all_tlstl_rm.append(rm_TLSTL)
            all_tlstl_ma.append(ma_TLSTL)
            all_stl_rm.append(rm_STL)
            all_stl_ma.append(ma_STL)

            if (r + 1) % 5 == 0 or (r + 1) == args.R:
                print(f"  h={h:.2f} progress {r + 1}/{args.R}", flush=True)

        m_tl_rm, _, se_tl_rm = summarize(all_tl_rm)
        m_mtl_rm, _, se_mtl_rm = summarize(all_mtl_rm)
        m_tlstl_rm, _, se_tlstl_rm = summarize(all_tlstl_rm)
        m_stl_rm, _, se_stl_rm = summarize(all_stl_rm)

        m_tl_ma, _, se_tl_ma = summarize(all_tl_ma)
        m_mtl_ma, _, se_mtl_ma = summarize(all_mtl_ma)
        m_tlstl_ma, _, se_tlstl_ma = summarize(all_tlstl_ma)
        m_stl_ma, _, se_stl_ma = summarize(all_stl_ma)

        K = len(m_tl_rm)
        print(f"\n=== Target Test (h={h:.2f}) ===")
        print(
            "Task | RMSE_TL-MTL ±SE | RMSE_MTL ±SE | "
            "RMSE_TL-STL ±SE | RMSE_STL ±SE | "
            "MAE_TL-MTL ±SE | MAE_MTL ±SE | "
            "MAE_TL-STL ±SE | MAE_STL ±SE"
        )
        for k in range(K):
            print(
                f" T{k+1}: "
                f"{m_tl_rm[k]:.3f}±{se_tl_rm[k]:.3f}, "
                f"{m_mtl_rm[k]:.3f}±{se_mtl_rm[k]:.3f}, "
                f"{m_tlstl_rm[k]:.3f}±{se_tlstl_rm[k]:.3f}, "
                f"{m_stl_rm[k]:.3f}±{se_stl_rm[k]:.3f} | "
                f"{m_tl_ma[k]:.3f}±{se_tl_ma[k]:.3f}, "
                f"{m_mtl_ma[k]:.3f}±{se_mtl_ma[k]:.3f}, "
                f"{m_tlstl_ma[k]:.3f}±{se_tlstl_ma[k]:.3f}, "
                f"{m_stl_ma[k]:.3f}±{se_stl_ma[k]:.3f}"
            )
