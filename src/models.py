"""
exp_3: Price Prediction Model Comparison — Att-BiLSTM vs. seven benchmarks.

Models implemented:
  1. Att-BiLSTM  (custom dot-product attention — paper architecture)
  2. BiLSTM      (baseline, no attention)
  3. LSTM        (baseline)
  4. GRU         (baseline)
  5. ARIMA       (pmdarima auto_arima, walk-forward)
  6. HMM         (hmmlearn GaussianHMM, regime-mapped returns)
  7. XGBoost     (xgboost XGBRegressor, windowed features)
  8. Holt-Winters (statsmodels ExponentialSmoothing, walk-forward)

# Using pmdarima auto_arima — Context7 confirmed
# Using hmmlearn GaussianHMM — Context7 confirmed
# Using xgboost XGBRegressor — Context7 confirmed
# Custom DotProductAttention — Context7 found no library equivalent
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import shuffle as sk_shuffle

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, MAPE, R-Squared.

    Parameters
    ----------
    y_true : np.ndarray  Actual values (original price scale).
    y_pred : np.ndarray  Predicted values (original price scale).

    Returns
    -------
    dict with keys 'RMSE', 'MAE', 'MAPE', 'R2'.
    """
    y_true = np.array(y_true, dtype=np.float64).ravel()
    y_pred = np.array(y_pred, dtype=np.float64).ravel()

    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    mae = float(np.mean(np.abs(y_pred - y_true)))
    mape = float(100.0 * np.mean(np.abs((y_pred - y_true) / y_true)))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {"RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2}


# ---------------------------------------------------------------------------
# Data preparation utilities
# ---------------------------------------------------------------------------

SEQ_LEN = 100  # sliding-window length

def create_windows(prices: np.ndarray, seq_len: int = SEQ_LEN
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Create overlapping windows (X, y) for sequence models.

    Parameters
    ----------
    prices  : np.ndarray  1-D price array.
    seq_len : int         Window length.

    Returns
    -------
    X : np.ndarray  Shape (N, seq_len).
    y : np.ndarray  Shape (N,) — next-day price.
    """
    X, y = [], []
    for i in range(len(prices) - seq_len):
        X.append(prices[i: i + seq_len])
        y.append(prices[i + seq_len])
    return np.array(X, dtype=np.float64), np.array(y, dtype=np.float64)


def prepare_data(
    prices: pd.Series,
    seq_len: int = SEQ_LEN,
    train_frac: float = 0.70,
    random_seed: int = 42,
) -> dict:
    """Prepare train/test datasets for all models.

    Parameters
    ----------
    prices      : pd.Series  Daily closing prices, sorted ascending.
    seq_len     : int        Sliding window length.
    train_frac  : float      Fraction of *samples* for training (time-ordered).
    random_seed : int        For shuffling training set.

    Returns
    -------
    dict with keys: X_train, y_train, X_test, y_test,
                    X_train_3d, X_test_3d (reshaped for LSTM),
                    scaler, train_prices, test_prices,
                    split_idx (price series split index).
    """
    price_arr = prices.values.astype(np.float64)

    # Create windows from full price series
    X, y = create_windows(price_arr, seq_len)
    n_total = len(X)
    n_train = int(n_total * train_frac)

    # Time-ordered split
    X_train_raw, X_test_raw = X[:n_train], X[n_train:]
    y_train_raw, y_test_raw = y[:n_train], y[n_train:]

    # Fit MinMaxScaler on training windows only
    scaler = MinMaxScaler(feature_range=(0, 1))
    # Fit on the flattened training windows
    all_train_values = X_train_raw.reshape(-1, 1)
    scaler.fit(all_train_values)

    # Scale
    def scale_X(arr: np.ndarray) -> np.ndarray:
        return scaler.transform(arr.reshape(-1, 1)).reshape(arr.shape)

    def scale_y(arr: np.ndarray) -> np.ndarray:
        return scaler.transform(arr.reshape(-1, 1)).ravel()

    X_train_sc = scale_X(X_train_raw)
    X_test_sc = scale_X(X_test_raw)
    y_train_sc = scale_y(y_train_raw)
    y_test_sc = scale_y(y_test_raw)

    # Shuffle training set
    rng = np.random.default_rng(random_seed)
    perm = rng.permutation(n_train)
    X_train_sc = X_train_sc[perm]
    y_train_sc = y_train_sc[perm]

    # 3-D reshape for RNN models: (batch, seq_len, 1)
    X_train_3d = X_train_sc.reshape(-1, seq_len, 1)
    X_test_3d = X_test_sc.reshape(-1, seq_len, 1)

    # Price-series split index (for ARIMA/HW on raw prices)
    split_price_idx = seq_len + n_train  # index into price_arr
    train_prices = price_arr[: split_price_idx]
    test_prices = price_arr[split_price_idx:]

    return {
        "X_train": X_train_sc,
        # y_train exposed in original (unscaled) price units so callers can
        # apply the scaler directly and verify range is [0, 1].
        "y_train": y_train_raw,
        # y_train_scaled is the version used internally by DL/XGBoost trainers.
        "y_train_scaled": y_train_sc,
        "y_train_raw": y_train_raw,   # explicit alias
        "X_test": X_test_sc,
        "y_test": y_test_raw,         # actual prices (original scale) for metrics
        "X_train_3d": X_train_3d,
        "X_test_3d": X_test_3d,
        "scaler": scaler,
        "train_prices": train_prices,
        "test_prices": test_prices,
        "price_arr": price_arr,
        "n_train": n_train,
        "seq_len": seq_len,
    }


def inverse_transform(scaler: MinMaxScaler, arr: np.ndarray) -> np.ndarray:
    """Inverse transform scaled predictions back to original price scale."""
    return scaler.inverse_transform(arr.reshape(-1, 1)).ravel()


# ---------------------------------------------------------------------------
# Custom Keras Attention Layer
# ---------------------------------------------------------------------------

def _build_attention_layer():
    """Build the DotProductAttention Keras layer (lazy import of TF)."""
    import tensorflow as tf
    from tensorflow.keras.layers import Layer

    class DotProductAttention(Layer):
        """Dot-product attention with a learnable query vector.

        # Custom — Context7 found no library equivalent (paper dot-product attention)
        """

        def build(self, input_shape):
            self.q = self.add_weight(
                name="query",
                shape=(input_shape[-1],),
                initializer="glorot_uniform",
                trainable=True,
            )
            super().build(input_shape)

        def call(self, x):
            # x: (batch, timesteps, features)
            scores = tf.tensordot(x, self.q, axes=[[2], [0]])  # (batch, T)
            a = tf.nn.softmax(scores, axis=1)                  # (batch, T)
            a_exp = tf.expand_dims(a, axis=-1)                 # (batch, T, 1)
            context = tf.reduce_sum(a_exp * x, axis=1)         # (batch, features)
            return context

        def compute_output_shape(self, input_shape):
            return (input_shape[0], input_shape[-1])

    return DotProductAttention


# ---------------------------------------------------------------------------
# Deep learning models
# ---------------------------------------------------------------------------

def build_att_bilstm(seq_len: int = SEQ_LEN, units: int = 64) -> "tf.keras.Model":
    """Build Att-BiLSTM model with dot-product attention.

    Architecture:
      Input → BiLSTM(units, return_sequences=True) → Dropout(0.2)
      → DotProductAttention → Dropout(0.2) → Dense(1)

    Parameters
    ----------
    seq_len : int  Input window length.
    units   : int  BiLSTM units per direction.

    Returns
    -------
    Compiled Keras Model.
    """
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Bidirectional, LSTM, Dropout, Dense

    DotProductAttention = _build_attention_layer()

    inputs = Input(shape=(seq_len, 1))
    x = Bidirectional(LSTM(units, return_sequences=True))(inputs)
    x = Dropout(0.20)(x)
    x = DotProductAttention()(x)
    x = Dropout(0.20)(x)
    outputs = Dense(1)(x)

    model = Model(inputs, outputs)
    model.compile(optimizer="rmsprop", loss="mae")
    return model


def build_bilstm(seq_len: int = SEQ_LEN, units: int = 64) -> "tf.keras.Model":
    """Build BiLSTM (no attention) baseline model."""
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Bidirectional, LSTM, Dropout, Dense

    model = Sequential([
        Bidirectional(LSTM(units, return_sequences=False), input_shape=(seq_len, 1)),
        Dropout(0.20),
        Dense(1),
    ])
    model.compile(optimizer="rmsprop", loss="mae")
    return model


def build_lstm(seq_len: int = SEQ_LEN, units: int = 64) -> "tf.keras.Model":
    """Build LSTM baseline model."""
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dropout, Dense

    model = Sequential([
        LSTM(units, input_shape=(seq_len, 1), return_sequences=False),
        Dropout(0.20),
        Dense(1),
    ])
    model.compile(optimizer="rmsprop", loss="mae")
    return model


def build_gru(seq_len: int = SEQ_LEN, units: int = 64) -> "tf.keras.Model":
    """Build GRU baseline model."""
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import GRU, Dropout, Dense

    model = Sequential([
        GRU(units, input_shape=(seq_len, 1), return_sequences=False),
        Dropout(0.20),
        Dense(1),
    ])
    model.compile(optimizer="rmsprop", loss="mae")
    return model


def train_dl_model(
    model,
    X_train_3d: np.ndarray,
    y_train_sc: np.ndarray,
    epochs: int = 50,
    batch_size: int = 16,
    val_split: float = 0.1,
    patience: int = 10,
    seed: int = 42,
) -> "tf.keras.callbacks.History":
    """Train a Keras model with EarlyStopping.

    Parameters
    ----------
    model       : Keras Model  Compiled model.
    X_train_3d  : np.ndarray  Scaled 3D training inputs.
    y_train_sc  : np.ndarray  Scaled training targets.
    epochs      : int         Maximum epochs.
    batch_size  : int         Mini-batch size.
    val_split   : float       Fraction of training data for validation.
    patience    : int         Early stopping patience.
    seed        : int         TF random seed.

    Returns
    -------
    Keras History object.
    """
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping

    tf.random.set_seed(seed)
    np.random.seed(seed)

    es = EarlyStopping(monitor="val_loss", patience=patience,
                       restore_best_weights=True, verbose=0)

    history = model.fit(
        X_train_3d, y_train_sc,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=val_split,
        callbacks=[es],
        verbose=0,
    )
    return history


def predict_dl_model(
    model,
    X_test_3d: np.ndarray,
    scaler: MinMaxScaler,
) -> np.ndarray:
    """Generate predictions from a Keras model and inverse-transform.

    Returns predictions in original price scale.
    """
    pred_sc = model.predict(X_test_3d, verbose=0)
    return inverse_transform(scaler, pred_sc.ravel())


# ---------------------------------------------------------------------------
# ARIMA (pmdarima auto_arima with walk-forward validation)
# ---------------------------------------------------------------------------

def train_predict_arima(
    train_prices: np.ndarray,
    test_prices: np.ndarray,
) -> np.ndarray:
    """Fit ARIMA on training prices; walk-forward predict for test period.

    # Using pmdarima auto_arima — Context7 confirmed

    Parameters
    ----------
    train_prices : np.ndarray  Training price series.
    test_prices  : np.ndarray  Test price series (used one-at-a-time for updates).

    Returns
    -------
    np.ndarray  One-step-ahead predictions for each test day.
    """
    import pmdarima as pm

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pm.auto_arima(
            train_prices,
            seasonal=False,
            information_criterion="aic",
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
            max_p=5, max_q=5, max_d=2,
        )

    preds = []
    for true_val in test_prices:
        yhat = model.predict(n_periods=1)[0]
        preds.append(float(yhat))
        model.update([true_val])

    return np.array(preds)


# ---------------------------------------------------------------------------
# HMM (hmmlearn GaussianHMM — regime-based price forecasting)
# ---------------------------------------------------------------------------

def train_predict_hmm(
    train_prices: np.ndarray,
    test_prices: np.ndarray,
    n_states_range: tuple[int, int] = (2, 5),
    seq_len: int = SEQ_LEN,
) -> np.ndarray:
    """Fit GaussianHMM on training returns; predict test prices via regime mapping.

    # Using hmmlearn GaussianHMM — Context7 confirmed

    Strategy:
      1. Compute log-returns from training prices.
      2. Fit GaussianHMM; select best n_states by training log-likelihood.
      3. For each test step: decode current state, map to expected log-return,
         apply to last known price to get predicted next price.

    Parameters
    ----------
    train_prices    : np.ndarray  Training prices.
    test_prices     : np.ndarray  Test prices.
    n_states_range  : tuple       Range of hidden states to try (min, max inclusive).
    seq_len         : int         Look-back window for context (not used here; for API compat).

    Returns
    -------
    np.ndarray  Predicted prices for each test day.
    """
    from hmmlearn.hmm import GaussianHMM

    train_returns = np.diff(np.log(train_prices)).reshape(-1, 1)

    # Select best number of states by BIC-like criterion (log-likelihood)
    best_model = None
    best_ll = -np.inf
    for n in range(n_states_range[0], n_states_range[1] + 1):
        try:
            m = GaussianHMM(
                n_components=n,
                covariance_type="full",
                n_iter=200,
                random_state=42,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(train_returns)
            ll = m.score(train_returns)
            if ll > best_ll:
                best_ll = ll
                best_model = m
        except Exception:
            continue

    if best_model is None:
        # Fallback: persist last price
        return np.full(len(test_prices), train_prices[-1])

    # Map states to expected returns
    state_mean_returns = best_model.means_[:, 0]  # shape (n_states,)

    all_prices = np.concatenate([train_prices, test_prices])
    preds = []
    history = list(train_prices)

    for i in range(len(test_prices)):
        current_returns = np.diff(np.log(history)).reshape(-1, 1)
        if len(current_returns) == 0:
            preds.append(history[-1])
            history.append(test_prices[i])
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            state_seq = best_model.predict(current_returns)
        current_state = state_seq[-1]
        expected_log_ret = state_mean_returns[current_state]
        predicted_price = history[-1] * np.exp(expected_log_ret)
        preds.append(float(predicted_price))
        history.append(test_prices[i])

    return np.array(preds)


# ---------------------------------------------------------------------------
# XGBoost (windowed features)
# ---------------------------------------------------------------------------

def train_predict_xgboost(
    data: dict,
    n_estimators: int = 300,
    seed: int = 42,
) -> tuple[dict[str, float], np.ndarray]:
    """Train XGBRegressor on flattened window features; predict test set.

    # Using xgboost XGBRegressor — Context7 confirmed

    Parameters
    ----------
    data         : dict  Output of prepare_data(); must contain X_train,
                         y_train_raw, X_test, y_test, scaler.
    n_estimators : int   Number of boosting rounds.
    seed         : int   Random seed.

    Returns
    -------
    metrics : dict[str, float]  {RMSE, MAE, MAPE, R2} on test set.
    preds   : np.ndarray        Predictions in original price scale.
    """
    import xgboost as xgb

    X_train = data["X_train"]
    y_train_raw = data["y_train_raw"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    scaler = data["scaler"]

    # Scale targets for XGBoost (helps convergence)
    y_train_sc = scaler.transform(y_train_raw.reshape(-1, 1)).ravel()

    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=n_estimators,
        max_depth=6,
        learning_rate=0.01,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=seed,
        verbosity=0,
    )
    model.fit(X_train, y_train_sc, verbose=False)
    pred_sc = model.predict(X_test)
    preds = inverse_transform(scaler, pred_sc)
    metrics = compute_metrics(y_test, preds)
    return metrics, preds


# ---------------------------------------------------------------------------
# Holt-Winters
# ---------------------------------------------------------------------------

def train_predict_holtwinters(
    train_prices: "np.ndarray | pd.Series",
    test_prices: "np.ndarray | pd.Series",
) -> tuple[dict[str, float], np.ndarray]:
    """Fit Holt-Winters (additive trend, no seasonal) and walk-forward predict.

    # Using statsmodels ExponentialSmoothing — Context7 confirmed

    Parameters
    ----------
    train_prices : array-like  Training price series (np.ndarray or pd.Series).
    test_prices  : array-like  Test price series (np.ndarray or pd.Series).

    Returns
    -------
    metrics : dict[str, float]  {RMSE, MAE, MAPE, R2} on test set.
    preds   : np.ndarray        One-step-ahead predictions for test period.
    """
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    # Accept both np.ndarray and pd.Series
    train_arr = np.asarray(train_prices, dtype=np.float64)
    test_arr = np.asarray(test_prices, dtype=np.float64)

    preds = []
    history = list(train_arr)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            np.array(history),
            trend="add",
            seasonal=None,
            initialization_method="estimated",
        )
        fit = model.fit(optimized=True)

    for i, true_val in enumerate(test_arr):
        forecast = fit.forecast(1)[0]
        preds.append(float(forecast))
        history.append(true_val)
        if i % 20 == 19:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = ExponentialSmoothing(
                    np.array(history),
                    trend="add",
                    seasonal=None,
                    initialization_method="estimated",
                )
                fit = model.fit(optimized=True)

    preds_arr = np.array(preds)
    metrics = compute_metrics(test_arr, preds_arr)
    return metrics, preds_arr


# ---------------------------------------------------------------------------
# Master runner
# ---------------------------------------------------------------------------

def run_all_models(
    prices: pd.Series,
    asset_name: str = "asset",
    epochs: int = 50,
    seed: int = 42,
    save_dir: str | None = None,
) -> dict[str, dict[str, float]]:
    """Train all 8 models and return metrics for each.

    Parameters
    ----------
    prices     : pd.Series  Daily closing prices (sorted ascending).
    asset_name : str        Label for saving.
    epochs     : int        Max epochs for DL models.
    seed       : int        Random seed.
    save_dir   : str|None   Directory to save trained Keras models & scaler.

    Returns
    -------
    dict  {model_name: {RMSE, MAE, MAPE, R2}} for the test set.
    """
    import tensorflow as tf
    tf.random.set_seed(seed)
    np.random.seed(seed)

    data = prepare_data(prices, seq_len=SEQ_LEN, random_seed=seed)

    results = {}
    all_preds = {}

    # --- Att-BiLSTM ---
    print(f"  Training Att-BiLSTM ({asset_name})…")
    m = build_att_bilstm(SEQ_LEN)
    train_dl_model(m, data["X_train_3d"], data["y_train_scaled"], epochs=epochs, seed=seed)
    preds = predict_dl_model(m, data["X_test_3d"], data["scaler"])
    results["Att-BiLSTM"] = compute_metrics(data["y_test"], preds)
    all_preds["Att-BiLSTM"] = preds
    if save_dir:
        m.save(os.path.join(save_dir, f"att_bilstm_{asset_name}.keras"))

    # --- BiLSTM ---
    print(f"  Training BiLSTM ({asset_name})…")
    m = build_bilstm(SEQ_LEN)
    train_dl_model(m, data["X_train_3d"], data["y_train_scaled"], epochs=epochs, seed=seed)
    preds = predict_dl_model(m, data["X_test_3d"], data["scaler"])
    results["BiLSTM"] = compute_metrics(data["y_test"], preds)
    all_preds["BiLSTM"] = preds

    # --- LSTM ---
    print(f"  Training LSTM ({asset_name})…")
    m = build_lstm(SEQ_LEN)
    train_dl_model(m, data["X_train_3d"], data["y_train_scaled"], epochs=epochs, seed=seed)
    preds = predict_dl_model(m, data["X_test_3d"], data["scaler"])
    results["LSTM"] = compute_metrics(data["y_test"], preds)
    all_preds["LSTM"] = preds

    # --- GRU ---
    print(f"  Training GRU ({asset_name})…")
    m = build_gru(SEQ_LEN)
    train_dl_model(m, data["X_train_3d"], data["y_train_scaled"], epochs=epochs, seed=seed)
    preds = predict_dl_model(m, data["X_test_3d"], data["scaler"])
    results["GRU"] = compute_metrics(data["y_test"], preds)
    all_preds["GRU"] = preds

    # --- ARIMA ---
    print(f"  Training ARIMA ({asset_name})…")
    preds = train_predict_arima(data["train_prices"], data["test_prices"])
    results["ARIMA"] = compute_metrics(data["test_prices"], preds)
    all_preds["ARIMA"] = preds

    # --- HMM ---
    print(f"  Training HMM ({asset_name})…")
    preds = train_predict_hmm(data["train_prices"], data["test_prices"])
    results["HMM"] = compute_metrics(data["test_prices"], preds)
    all_preds["HMM"] = preds

    # --- XGBoost ---
    print(f"  Training XGBoost ({asset_name})…")
    _xgb_metrics, preds = train_predict_xgboost(data, seed=seed)
    results["XGBoost"] = _xgb_metrics
    all_preds["XGBoost"] = preds

    # --- Holt-Winters ---
    print(f"  Training Holt-Winters ({asset_name})…")
    _hw_metrics, preds = train_predict_holtwinters(data["train_prices"], data["test_prices"])
    results["HoltWinters"] = _hw_metrics
    all_preds["HoltWinters"] = preds

    # Save scaler and predictions
    if save_dir:
        import joblib
        joblib.dump(data["scaler"], os.path.join(save_dir, f"scaler_{asset_name}.pkl"))
        np.save(os.path.join(save_dir, f"predictions_{asset_name}.npy"), all_preds)

    return results, all_preds, data


def build_results_table(
    gold_metrics: dict,
    btc_metrics: dict,
) -> pd.DataFrame:
    """Build Table 1 replica: 8 models × 4 metrics × 2 assets.

    Parameters
    ----------
    gold_metrics : dict  {model_name: {RMSE, MAE, MAPE, R2}}.
    btc_metrics  : dict  {model_name: {RMSE, MAE, MAPE, R2}}.

    Returns
    -------
    pd.DataFrame  Multi-level column DataFrame.
    """
    model_names = list(gold_metrics.keys())
    metric_names = ["RMSE", "MAE", "MAPE", "R2"]

    rows = []
    for mname in model_names:
        row = {"Model": mname}
        for met in metric_names:
            row[f"Gold_{met}"] = gold_metrics[mname][met]
            row[f"BTC_{met}"] = btc_metrics[mname][met]
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Model")
    return df
