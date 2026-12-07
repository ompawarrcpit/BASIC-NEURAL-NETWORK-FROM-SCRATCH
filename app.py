"""NeuroDigits – Basic Neural Network from Scratch (Streamlit Dashboard)."""

from pathlib import Path
import sys
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.dataset_loader import (
    DatasetDownloadError,
    get_class_counts,
    get_sample_images,
    load_mnist,
)
from neural_network.model import NeuroDigitsNN
from utils.canvas import render_digit_canvas
from utils.evaluation import (
    compute_classification_report,
    compute_confusion_matrix,
    get_misclassified_indices,
)
from utils.preprocessing import (
    ImagePreprocessingError,
    decode_canvas_data_url,
    load_uploaded_image,
    preprocess_pil_image,
)
from utils.visualization import (
    generate_logo,
    plot_accuracy_curve,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_loss_curve,
    plot_mnist_samples,
    plot_prediction_probabilities,
)

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ASSETS_DIR = PROJECT_ROOT / "assets"
SAVED_WEIGHTS_PATH = MODELS_DIR / "saved_weights.npz"
LOGO_PATH = ASSETS_DIR / "logo.png"

st.set_page_config(
    page_title="NeuroDigits | ANN from Scratch",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def ensure_logo() -> Path:
    if not LOGO_PATH.exists():
        generate_logo(LOGO_PATH)
    return LOGO_PATH


@st.cache_data(show_spinner="Loading MNIST dataset...")
def get_mnist_data(test_size: Optional[float] = None):
    return load_mnist(normalize=True, flatten=True, test_size=test_size)


def init_session_state() -> None:
    if "theme" not in st.session_state:
        st.session_state.theme = "dark"
    if "model" not in st.session_state:
        model = NeuroDigitsNN(input_size=784, hidden_size=128, output_size=10, learning_rate=0.1)
        if SAVED_WEIGHTS_PATH.exists():
            try:
                model.load_weights(SAVED_WEIGHTS_PATH)
                st.session_state.model_source = "Loaded from saved_weights.npz"
            except Exception:
                st.session_state.model_source = "Initialized (Untrained)"
        else:
            st.session_state.model_source = "Initialized (Untrained)"
        st.session_state.model = model
    if "eval_cache" not in st.session_state:
        st.session_state.eval_cache = None
    if "sample_seed" not in st.session_state:
        st.session_state.sample_seed = 42
    if "test_digit_sample" not in st.session_state:
        st.session_state.test_digit_sample = None


def inject_theme_css(theme: str) -> None:
    if theme == "light":
        bg_gradient = "linear-gradient(135deg, #F8FAFC 0%, #EFF6FF 55%, #EEF2FF 100%)"
        sidebar_bg = "linear-gradient(180deg, #FFFFFF 0%, #F1F5F9 100%)"
        card_bg = "rgba(255, 255, 255, 0.88)"
        card_border = "rgba(148, 163, 184, 0.35)"
        text_primary = "#0F172A"
        text_muted = "#475569"
        accent = "#2563EB"
        accent_2 = "#7C3AED"
        shadow = "0 10px 28px rgba(15, 23, 42, 0.08)"
    else:
        bg_gradient = "linear-gradient(135deg, #060B19 0%, #0F172A 55%, #161B33 100%)"
        sidebar_bg = "linear-gradient(180deg, #0B1120 0%, #111827 100%)"
        card_bg = "rgba(17, 25, 45, 0.78)"
        card_border = "rgba(56, 189, 248, 0.22)"
        text_primary = "#F1F5F9"
        text_muted = "#94A3B8"
        accent = "#38BDF8"
        accent_2 = "#818CF8"
        shadow = "0 12px 32px rgba(2, 6, 23, 0.55)"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: {text_primary};
        }}

        .stApp {{
            background: {bg_gradient};
            color: {text_primary};
        }}

        section[data-testid="stSidebar"] {{
            background: {sidebar_bg};
            border-right: 1px solid {card_border};
        }}

        section[data-testid="stSidebar"] * {{
            color: {text_primary};
        }}

        h1, h2, h3, h4, p, li, label, span {{
            color: {text_primary};
        }}

        .nd-hero {{
            background: {card_bg};
            border: 1px solid {card_border};
            border-radius: 20px;
            padding: 28px 30px;
            box-shadow: {shadow};
            backdrop-filter: blur(12px);
            margin-bottom: 20px;
        }}

        .nd-gradient-title {{
            font-size: 2.15rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, {accent}, {accent_2});
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0 0 8px 0;
        }}

        .nd-subtitle {{
            color: {text_muted};
            font-size: 1.02rem;
            margin: 0;
            line-height: 1.55;
        }}

        .nd-card {{
            background: {card_bg};
            border: 1px solid {card_border};
            border-radius: 16px;
            padding: 18px 20px;
            box-shadow: {shadow};
            backdrop-filter: blur(10px);
            height: 100%;
        }}

        .nd-kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {text_muted};
            margin-bottom: 6px;
        }}

        .nd-kpi-value {{
            font-size: 1.75rem;
            font-weight: 800;
            color: {text_primary};
            line-height: 1.15;
        }}

        .nd-kpi-sub {{
            font-size: 0.82rem;
            color: {accent};
            margin-top: 6px;
            font-weight: 500;
        }}

        .nd-badge {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid {card_border};
            background: rgba(56, 189, 248, 0.12);
            color: {accent};
        }}

        .nd-pred-box {{
            background: {card_bg};
            border: 2px solid {accent};
            border-radius: 18px;
            padding: 20px;
            text-align: center;
            box-shadow: {shadow};
        }}

        .nd-pred-digit {{
            font-size: 4.2rem;
            font-weight: 800;
            line-height: 1;
            background: linear-gradient(135deg, {accent}, {accent_2});
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 6px 0;
        }}

        .stButton > button {{
            border-radius: 10px;
            font-weight: 600;
            transition: transform 0.12s ease, box-shadow 0.12s ease;
        }}

        .stButton > button:hover {{
            transform: translateY(-1px);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="nd-card">
            <div class="nd-kpi-label">{label}</div>
            <div class="nd-kpi-value">{value}</div>
            <div class="nd-kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def evaluate_and_cache(model: NeuroDigitsNN, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
    probs = model.predict_proba(X_test)
    preds = np.argmax(probs, axis=1)
    loss, acc = model.evaluate(X_test, y_test)
    cm = compute_confusion_matrix(y_test, preds, num_classes=10)
    per_class, summary = compute_classification_report(cm)
    result = {
        "probs": probs,
        "preds": preds,
        "loss": loss,
        "acc": acc,
        "cm": cm,
        "per_class": per_class,
        "summary": summary,
    }
    st.session_state.eval_cache = result
    return result


def safe_load_dataset(test_size: Optional[float] = None):
    try:
        return get_mnist_data(test_size=test_size)
    except DatasetDownloadError as exc:
        st.error(f"Dataset Loading Error: {exc}")
        st.info(
            "Ensure you have an active internet connection on first launch so the MNIST IDX files "
            "can be downloaded and cached in `dataset/data/`."
        )
        return None


def page_home(theme: str) -> None:
    logo_file = ensure_logo()
    col_logo, col_hero = st.columns([1, 4.5], vertical_alignment="center")
    with col_logo:
        st.image(str(logo_file), width=140)
    with col_hero:
        st.markdown(
            """
            <div class="nd-hero">
                <span class="nd-badge">Pure NumPy • Zero ML Frameworks</span>
                <h1 class="nd-gradient-title">NeuroDigits – Neural Network from Scratch</h1>
                <p class="nd-subtitle">
                    An end-to-end handwritten digit recognition platform built manually with
                    <strong>Python &amp; NumPy</strong> — featuring vectorized forward propagation,
                    ReLU &amp; Softmax activations, manual backpropagation, gradient descent,
                    and real-time interactive digit recognition.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    model: NeuroDigitsNN = st.session_state.model
    data = safe_load_dataset()

    test_acc_str = "Untrained"
    test_acc_sub = "Train or load weights"
    if model.is_trained and data is not None:
        (_, _), (X_test, y_test) = data
        if st.session_state.eval_cache is None:
            eval_res = evaluate_and_cache(model, X_test, y_test)
        else:
            eval_res = st.session_state.eval_cache
        test_acc_str = f"{eval_res['acc'] * 100:.2f}%"
        test_acc_sub = f"{eval_res['summary']['total_correct']:,} / {eval_res['summary']['total_samples']:,} test digits"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Network Topology", "784 → 128 → 10", "3-Layer Dense ANN")
    with c2:
        render_kpi_card("Trainable Parameters", f"{model.parameter_count():,}", "Weights & Biases (float64)")
    with c3:
        dataset_val = "70,000" if data is not None else "Offline"
        render_kpi_card("MNIST Dataset", dataset_val, "60k Train / 10k Test (28×28)")
    with c4:
        render_kpi_card("Test Set Accuracy", test_acc_str, test_acc_sub)

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([1.2, 1.0])
    with left:
        st.markdown(
            """
            <div class="nd-card">
                <h3>Core Architecture Highlights</h3>
                <ul>
                    <li><strong>Input Layer (784 neurons):</strong> Flattened 28×28 grayscale pixels normalized to [0, 1].</li>
                    <li><strong>Hidden Layer (128 neurons):</strong> He-initialized dense weights with manual ReLU activation.</li>
                    <li><strong>Output Layer (10 neurons):</strong> Numerically stable Softmax producing digit probabilities (0–9).</li>
                    <li><strong>Optimization:</strong> Manual chain-rule backpropagation + Mini-Batch Gradient Descent + Cross-Entropy Loss.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f"""
            <div class="nd-card">
                <h3>Active Model Status</h3>
                <p><strong>Status:</strong> {st.session_state.model_source}</p>
                <p><strong>Learning Rate:</strong> <code>{model.learning_rate}</code></p>
                <p><strong>Saved Weights File:</strong> <code>{'Available' if SAVED_WEIGHTS_PATH.exists() else 'Not saved yet'}</code></p>
                <p>Use the sidebar to explore the MNIST dataset, train from scratch, draw or upload digits, and inspect analytics.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def page_dataset_explorer(theme: str) -> None:
    st.markdown(
        """
        <div class="nd-hero">
            <h1 class="nd-gradient-title">Dataset Explorer</h1>
            <p class="nd-subtitle">Inspect normalized MNIST handwritten digits, class balance, and raw 28×28 pixel intensity matrices.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    data = safe_load_dataset()
    if data is None:
        return
    (X_train, y_train), (X_test, y_test) = data

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Training Samples", f"{X_train.shape[0]:,}", f"Shape: {X_train.shape}")
    with c2:
        render_kpi_card("Testing Samples", f"{X_test.shape[0]:,}", f"Shape: {X_test.shape}")
    with c3:
        render_kpi_card("Pixel Range", f"[{X_train.min():.1f}, {X_train.max():.1f}]", "Normalized float64")
    with c4:
        render_kpi_card("Classes", "10 Digits", "Labels 0 through 9")

    st.markdown("<br>", unsafe_allow_html=True)

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.2, 1.2, 1.2, 1.0])
    with ctrl1:
        split_choice = st.selectbox("Dataset Split", ["Training Set (60,000)", "Test Set (10,000)"])
    with ctrl2:
        digit_filter = st.selectbox("Filter by Digit", ["All Digits"] + [str(i) for i in range(10)])
    with ctrl3:
        num_samples = st.slider("Number of Samples", min_value=5, max_value=25, value=15, step=5)
    with ctrl4:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        if st.button("Shuffle Samples", width="stretch"):
            st.session_state.sample_seed = int(np.random.default_rng().integers(0, 100000))

    X_active, y_active = (X_train, y_train) if "Training" in split_choice else (X_test, y_test)
    digit_val = None if digit_filter == "All Digits" else int(digit_filter)
    samples_x, samples_y = get_sample_images(
        X_active,
        y_active,
        digit=digit_val,
        num_samples=num_samples,
        seed=st.session_state.sample_seed,
    )

    fig_samples = plot_mnist_samples(samples_x, samples_y, cols=5, theme=theme)
    st.pyplot(fig_samples, width="stretch")
    plt.close(fig_samples)

    col_dist, col_inspect = st.columns([1.2, 1.0])
    with col_dist:
        st.subheader("Class Distribution")
        tr_counts = get_class_counts(y_train)
        te_counts = get_class_counts(y_test)
        fig_dist = plot_class_distribution(tr_counts, te_counts, theme=theme)
        st.pyplot(fig_dist, width="stretch")
        plt.close(fig_dist)

    with col_inspect:
        st.subheader("Single Sample Pixel Inspector")
        idx_sel = st.number_input("Sample Index in Current Grid", min_value=0, max_value=len(samples_x) - 1, value=0)
        img_28 = samples_x[int(idx_sel)]
        lbl_val = int(samples_y[int(idx_sel)])
        st.write(f"**True Digit:** `{lbl_val}` | **Mean Intensity:** `{img_28.mean():.4f}` | **Non-zero Pixels:** `{int(np.sum(img_28 > 0.05))}/784`")
        fig_single, ax_s = plt.subplots(figsize=(3.5, 3.5), dpi=130)
        fig_single.patch.set_facecolor("#0F172A" if theme == "dark" else "#FFFFFF")
        ax_s.imshow(img_28, cmap="viridis")
        ax_s.set_title(f"28×28 Normalized Matrix (Digit {lbl_val})", color="#F1F5F9" if theme == "dark" else "#0F172A", fontsize=10)
        ax_s.axis("off")
        st.pyplot(fig_single, width="content")
        plt.close(fig_single)


def page_train_model(theme: str) -> None:
    st.markdown(
        """
        <div class="nd-hero">
            <h1 class="nd-gradient-title">Train Neural Network</h1>
            <p class="nd-subtitle">Configure hyperparameters and train the 784 → 128 → 10 ANN from scratch using vectorized NumPy gradient descent.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_cfg, col_status = st.columns([1.15, 1.0])
    with col_cfg:
        st.subheader("Hyperparameters")
        epochs = st.slider("Epochs", min_value=1, max_value=40, value=15, step=1)
        learning_rate = st.select_slider(
            "Learning Rate (η)",
            options=[0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3],
            value=0.1,
        )
        batch_option = st.selectbox("Mini-Batch Size", ["64 (Recommended)", "32", "128", "256", "Full Batch (60,000)"])
        batch_size = None if "Full" in batch_option else int(batch_option.split()[0])

        split_mode = st.radio(
            "Dataset Split Strategy",
            ["Standard MNIST (60,000 Train / 10,000 Test)", "Custom Train/Test Split"],
            horizontal=True,
        )
        custom_test_ratio = None
        if "Custom" in split_mode:
            custom_test_ratio = st.slider("Test Split Ratio", min_value=0.10, max_value=0.40, value=0.20, step=0.05)

        auto_save = st.checkbox("Auto-save trained weights & output plots", value=True)

        btn_train, btn_load = st.columns(2)
        start_clicked = btn_train.button("Start Training (From Scratch)", type="primary", width="stretch")
        load_clicked = btn_load.button("Load Saved Weights", width="stretch")

    with col_status:
        st.subheader("Model & Weight Management")
        model: NeuroDigitsNN = st.session_state.model
        st.info(f"**Active Model:** {st.session_state.model_source}")
        st.write(f"- **Architecture:** `784 → 128 (ReLU) → 10 (Softmax)`")
        st.write(f"- **Parameters:** `{model.parameter_count():,}`")
        st.write(f"- **Weights Path:** `models/saved_weights.npz` ({'Exists' if SAVED_WEIGHTS_PATH.exists() else 'Not found'})")

        if load_clicked:
            if not SAVED_WEIGHTS_PATH.exists():
                st.error("No saved weights found at `models/saved_weights.npz`. Train the model first.")
            else:
                try:
                    loaded_model = NeuroDigitsNN(784, 128, 10)
                    loaded_model.load_weights(SAVED_WEIGHTS_PATH)
                    st.session_state.model = loaded_model
                    st.session_state.model_source = "Loaded from saved_weights.npz"
                    st.session_state.eval_cache = None
                    st.success("Successfully loaded saved weights into active model!")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to load weights: {exc}")

    if start_clicked:
        data = safe_load_dataset(test_size=custom_test_ratio)
        if data is None:
            return
        (X_train, y_train), (X_test, y_test) = data

        fresh_model = NeuroDigitsNN(
            input_size=784,
            hidden_size=128,
            output_size=10,
            learning_rate=learning_rate,
            seed=42,
        )

        st.markdown("---")
        st.subheader("Live Training Progress")
        progress_bar = st.progress(0.0, text="Initializing weights from scratch...")
        live_metrics_placeholder = st.empty()
        live_charts_placeholder = st.empty()

        live_hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

        def on_epoch_end(epoch: int, total: int, metrics: Dict[str, float]) -> None:
            live_hist["train_loss"].append(metrics["train_loss"])
            live_hist["train_acc"].append(metrics["train_acc"])
            live_hist["val_loss"].append(metrics.get("val_loss", metrics["train_loss"]))
            live_hist["val_acc"].append(metrics.get("val_acc", metrics["train_acc"]))

            pct = epoch / total
            progress_bar.progress(
                pct,
                text=(
                    f"Epoch {epoch}/{total} — "
                    f"Train Loss: {metrics['train_loss']:.4f} | "
                    f"Train Acc: {metrics['train_acc'] * 100:.2f}% | "
                    f"Test Acc: {metrics['val_acc'] * 100:.2f}%"
                ),
            )

            with live_metrics_placeholder.container():
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Epoch", f"{epoch} / {total}")
                m2.metric("Train Loss", f"{metrics['train_loss']:.4f}")
                m3.metric("Train Accuracy", f"{metrics['train_acc'] * 100:.2f}%")
                m4.metric("Test Accuracy", f"{metrics['val_acc'] * 100:.2f}%")

            with live_charts_placeholder.container():
                ch1, ch2 = st.columns(2)
                with ch1:
                    f1 = plot_loss_curve(live_hist["train_loss"], live_hist["val_loss"], theme=theme)
                    st.pyplot(f1, width="stretch")
                    plt.close(f1)
                with ch2:
                    f2 = plot_accuracy_curve(live_hist["train_acc"], live_hist["val_acc"], theme=theme)
                    st.pyplot(f2, width="stretch")
                    plt.close(f2)

        history = fresh_model.train(
            X_train=X_train,
            y_train=y_train,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            X_val=X_test,
            y_val=y_test,
            progress_callback=on_epoch_end,
            reset_weights=True,
        )

        st.session_state.model = fresh_model
        st.session_state.model_source = f"Trained in-session ({epochs} epochs, lr={learning_rate})"
        eval_res = evaluate_and_cache(fresh_model, X_test, y_test)

        if auto_save:
            fresh_model.save_weights(
                SAVED_WEIGHTS_PATH,
                metadata={"test_accuracy": eval_res["acc"], "test_loss": eval_res["loss"]},
            )
            f_loss = plot_loss_curve(
                history["train_loss"],
                history["val_loss"],
                theme=theme,
                save_path=OUTPUTS_DIR / "loss_curve.png",
            )
            plt.close(f_loss)
            f_acc = plot_accuracy_curve(
                history["train_acc"],
                history["val_acc"],
                theme=theme,
                save_path=OUTPUTS_DIR / "accuracy_curve.png",
            )
            plt.close(f_acc)
            f_cm = plot_confusion_matrix(
                eval_res["cm"],
                theme=theme,
                save_path=OUTPUTS_DIR / "confusion_matrix.png",
            )
            plt.close(f_cm)
            st.success(
                f"Training complete! Final Test Accuracy: **{eval_res['acc'] * 100:.2f}%**. "
                f"Weights saved to `models/saved_weights.npz` and charts exported to `outputs/`."
            )
        else:
            st.success(f"Training complete! Final Test Accuracy: **{eval_res['acc'] * 100:.2f}%**.")

    if st.session_state.model.history.get("train_loss"):
        st.markdown("### Latest Training History")
        hist = st.session_state.model.history
        df_hist = pd.DataFrame(
            {
                "Epoch": np.arange(1, len(hist["train_loss"]) + 1),
                "Train Loss": np.round(hist["train_loss"], 5),
                "Train Accuracy (%)": np.round(np.array(hist["train_acc"]) * 100.0, 2),
                "Test Loss": np.round(hist["val_loss"], 5) if hist.get("val_loss") else np.nan,
                "Test Accuracy (%)": np.round(np.array(hist["val_acc"]) * 100.0, 2) if hist.get("val_acc") else np.nan,
                "Time (s)": np.round(hist["epoch_time"], 2) if hist.get("epoch_time") else np.nan,
            }
        )
        st.dataframe(df_hist, width="stretch", hide_index=True)


def _display_prediction_result(
    model: NeuroDigitsNN,
    vec_1x784: np.ndarray,
    img_28: np.ndarray,
    theme: str,
    true_label: Optional[int] = None,
) -> None:
    probs = model.predict_proba(vec_1x784)[0]
    pred_digit = int(np.argmax(probs))
    confidence = float(probs[pred_digit]) * 100.0

    top3_idx = np.argsort(-probs)[:3]

    c_preview, c_result, c_chart = st.columns([0.9, 1.0, 1.8])
    with c_preview:
        st.markdown("**Model Input (28×28)**")
        fig_p, ax_p = plt.subplots(figsize=(3.0, 3.0), dpi=130)
        fig_p.patch.set_facecolor("#0F172A" if theme == "dark" else "#FFFFFF")
        ax_p.imshow(img_28, cmap="gray", vmin=0.0, vmax=1.0)
        ax_p.axis("off")
        st.pyplot(fig_p, width="stretch")
        plt.close(fig_p)
        if true_label is not None:
            st.caption(f"Ground Truth Label: **{true_label}**")

    with c_result:
        st.markdown(
            f"""
            <div class="nd-pred-box">
                <div class="nd-kpi-label">Predicted Digit</div>
                <div class="nd-pred-digit">{pred_digit}</div>
                <div class="nd-kpi-sub">Confidence: {confidence:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Top 3 Candidates**")
        for rank, idx in enumerate(top3_idx, start=1):
            st.write(f"{rank}. Digit **{int(idx)}** — `{probs[idx] * 100:.2f}%`")

    with c_chart:
        fig_prob = plot_prediction_probabilities(probs, pred_digit, theme=theme)
        st.pyplot(fig_prob, width="stretch")
        plt.close(fig_prob)


def page_digit_recognition(theme: str) -> None:
    st.markdown(
        """
        <div class="nd-hero">
            <h1 class="nd-gradient-title">Digit Recognition</h1>
            <p class="nd-subtitle">Draw a handwritten digit on the interactive canvas, upload an image file, or test directly on random MNIST digits.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model: NeuroDigitsNN = st.session_state.model
    if not model.is_trained:
        st.warning("The neural network currently has untrained random weights. Predictions will not be accurate until you train or load weights.")
        if SAVED_WEIGHTS_PATH.exists() and st.button("Load Saved Weights (`models/saved_weights.npz`)"):
            model.load_weights(SAVED_WEIGHTS_PATH)
            st.session_state.model_source = "Loaded from saved_weights.npz"
            st.rerun()

    tab_draw, tab_upload, tab_mnist = st.tabs(["Draw Digit (Canvas)", "Upload Image", "Test Random MNIST Digit"])

    with tab_draw:
        col_pad, col_info = st.columns([1.0, 1.8])
        with col_pad:
            brush_size = st.slider("Brush Thickness", min_value=10, max_value=30, value=18, step=2)
            canvas_data_url = render_digit_canvas(brush_size=brush_size, theme=theme, key="nd_draw_pad")
        with col_info:
            if canvas_data_url:
                try:
                    pil_img = decode_canvas_data_url(canvas_data_url)
                    vec, img_28 = preprocess_pil_image(pil_img)
                    _display_prediction_result(model, vec, img_28, theme=theme)
                except ImagePreprocessingError as exc:
                    st.warning(str(exc))
            else:
                st.markdown(
                    """
                    <div class="nd-card">
                        <h3>Ready for Input</h3>
                        <p>Draw any digit from <strong>0 to 9</strong> inside the dark pad on the left.
                        Every stroke automatically centers, scales to 20×20 inside a 28×28 MNIST frame,
                        and runs through the NumPy neural network in real time.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with tab_upload:
        uploaded = st.file_uploader(
            "Upload a handwritten digit image (PNG, JPG, JPEG, BMP, WEBP)",
            type=None,
            help="Supports both light backgrounds (dark ink on paper) and dark backgrounds (white digit on black).",
        )
        if uploaded is not None:
            try:
                pil_img = load_uploaded_image(uploaded)
                vec, img_28 = preprocess_pil_image(pil_img)
                st.image(pil_img, caption=f"Uploaded Image: {uploaded.name} ({pil_img.width}×{pil_img.height})", width=180)
                st.markdown("---")
                _display_prediction_result(model, vec, img_28, theme=theme)
            except ImagePreprocessingError as exc:
                st.error(f"Invalid Image Input: {exc}")

    with tab_mnist:
        data = safe_load_dataset()
        if data is not None:
            (_, _), (X_test, y_test) = data
            if st.button("Pick Random Test Digit", type="primary") or st.session_state.test_digit_sample is None:
                rand_idx = int(np.random.default_rng().integers(0, X_test.shape[0]))
                st.session_state.test_digit_sample = (X_test[rand_idx], int(y_test[rand_idx]))
            sample_vec, sample_lbl = st.session_state.test_digit_sample
            _display_prediction_result(
                model,
                sample_vec.reshape(1, 784),
                sample_vec.reshape(28, 28),
                theme=theme,
                true_label=sample_lbl,
            )


def page_performance_analytics(theme: str) -> None:
    st.markdown(
        """
        <div class="nd-hero">
            <h1 class="nd-gradient-title">Performance Analytics</h1>
            <p class="nd-subtitle">Comprehensive evaluation on the 10,000-image MNIST test set: loss curves, accuracy, confusion matrix, per-digit metrics, and error analysis.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model: NeuroDigitsNN = st.session_state.model
    data = safe_load_dataset()
    if data is None:
        return
    (_, _), (X_test, y_test) = data

    if not model.is_trained:
        st.warning("Model has not been trained yet. Go to **Train Model** to train from scratch or load saved weights.")
        return

    eval_res = st.session_state.eval_cache or evaluate_and_cache(model, X_test, y_test)
    summary = eval_res["summary"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Test Accuracy", f"{eval_res['acc'] * 100:.2f}%", f"{summary['total_correct']:,} / {summary['total_samples']:,} correct")
    with k2:
        render_kpi_card("Test Loss", f"{eval_res['loss']:.4f}", "Cross-Entropy Loss")
    with k3:
        render_kpi_card("Macro F1-Score", f"{summary['macro_f1'] * 100:.2f}%", "Balanced across 10 digits")
    with k4:
        render_kpi_card("Macro Precision", f"{summary['macro_precision'] * 100:.2f}%", f"Recall: {summary['macro_recall'] * 100:.2f}%")

    st.markdown("<br>", unsafe_allow_html=True)

    hist = model.history
    if hist.get("train_loss"):
        c_loss, c_acc = st.columns(2)
        with c_loss:
            fig_loss = plot_loss_curve(hist["train_loss"], hist.get("val_loss"), theme=theme)
            st.pyplot(fig_loss, width="stretch")
            plt.close(fig_loss)
        with c_acc:
            fig_acc = plot_accuracy_curve(hist["train_acc"], hist.get("val_acc"), theme=theme)
            st.pyplot(fig_acc, width="stretch")
            plt.close(fig_acc)
    else:
        st.info("Epoch-by-epoch training history is empty; train a new session to view training progression curves.")

    col_cm, col_tbl = st.columns([1.25, 1.0])
    with col_cm:
        st.subheader("Confusion Matrix")
        fig_cm = plot_confusion_matrix(eval_res["cm"], theme=theme)
        st.pyplot(fig_cm, width="stretch")
        plt.close(fig_cm)

    with col_tbl:
        st.subheader("Per-Digit Classification Report")
        df_rep = pd.DataFrame(eval_res["per_class"])
        df_rep["Precision"] = (df_rep["Precision"] * 100).round(2).astype(str) + "%"
        df_rep["Recall"] = (df_rep["Recall"] * 100).round(2).astype(str) + "%"
        df_rep["F1-Score"] = (df_rep["F1-Score"] * 100).round(2).astype(str) + "%"
        st.dataframe(df_rep, width="stretch", hide_index=True)

    st.subheader("Misclassified Test Samples Explorer")
    wrong_idx = get_misclassified_indices(y_test, eval_res["preds"], probs=eval_res["probs"], limit=10)
    if len(wrong_idx) > 0:
        fig_err = plot_mnist_samples(
            X_test[wrong_idx].reshape(-1, 28, 28),
            y_test[wrong_idx],
            preds=eval_res["preds"][wrong_idx],
            cols=5,
            theme=theme,
        )
        st.pyplot(fig_err, width="stretch")
        plt.close(fig_err)
    else:
        st.success("Zero misclassifications on the test set!")


def page_about(theme: str) -> None:
    st.markdown(
        """
        <div class="nd-hero">
            <h1 class="nd-gradient-title">About NeuroDigits</h1>
            <p class="nd-subtitle">Architectural design, mathematical derivations, and pure-NumPy implementation methodology.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="nd-card">
                <h3>Neural Network Architecture</h3>
                <ul>
                    <li><strong>Input Layer:</strong> 784 units (flattened 28×28 normalized grayscale pixels).</li>
                    <li><strong>Hidden Layer:</strong> 128 units with He weight initialization and ReLU activation.</li>
                    <li><strong>Output Layer:</strong> 10 units with Xavier initialization and numerically stable Softmax.</li>
                    <li><strong>Total Parameters:</strong> (784×128 + 128) + (128×10 + 10) = <strong>101,770</strong>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="nd-card">
                <h3>Pure-NumPy Guarantee</h3>
                <p>Every mathematical building block is implemented manually in Python and NumPy without TensorFlow, PyTorch, Keras, or Scikit-learn:</p>
                <ul>
                    <li><code>neural_network/activations.py</code> — ReLU, ReLU derivative, Softmax</li>
                    <li><code>neural_network/loss.py</code> — One-hot encoding &amp; Cross-Entropy Loss</li>
                    <li><code>neural_network/backpropagation.py</code> — Vectorized chain-rule gradients</li>
                    <li><code>neural_network/optimizer.py</code> — Mini-Batch Gradient Descent</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Mathematical Formulation")
    st.markdown("**1. Forward Propagation**")
    st.latex(r"Z^{[1]} = X W^{[1]} + b^{[1]}, \quad A^{[1]} = \text{ReLU}(Z^{[1]}) = \max(0, Z^{[1]})")
    st.latex(r"Z^{[2]} = A^{[1]} W^{[2]} + b^{[2]}, \quad A^{[2]} = \text{Softmax}(Z^{[2]})_i = \frac{e^{Z^{[2]}_i - \max(Z^{[2]})}}{\sum_{j=0}^{9} e^{Z^{[2]}_j - \max(Z^{[2]})}}")

    st.markdown("**2. Categorical Cross-Entropy Loss**")
    st.latex(r"\mathcal{L}(Y, A^{[2]}) = -\frac{1}{m} \sum_{i=1}^{m} \sum_{k=0}^{9} Y_{i,k} \log\left(\text{clip}(A^{[2]}_{i,k}, \epsilon, 1-\epsilon)\right)")

    st.markdown("**3. Backpropagation & Gradient Descent**")
    st.latex(r"\frac{\partial \mathcal{L}}{\partial Z^{[2]}} = \frac{A^{[2]} - Y}{m}, \quad \frac{\partial \mathcal{L}}{\partial W^{[2]}} = (A^{[1]})^T \frac{\partial \mathcal{L}}{\partial Z^{[2]}}, \quad \frac{\partial \mathcal{L}}{\partial b^{[2]}} = \sum_{i=1}^{m} \frac{\partial \mathcal{L}}{\partial Z^{[2]}_i}")
    st.latex(r"\frac{\partial \mathcal{L}}{\partial Z^{[1]}} = \left(\frac{\partial \mathcal{L}}{\partial Z^{[2]}} (W^{[2]})^T\right) \odot \mathbb{I}(Z^{[1]} > 0), \quad W \leftarrow W - \eta \frac{\partial \mathcal{L}}{\partial W}")


def main() -> None:
    init_session_state()

    with st.sidebar:
        logo_file = ensure_logo()
        col_l, col_t = st.columns([1, 2.2], vertical_alignment="center")
        with col_l:
            st.image(str(logo_file), width=58)
        with col_t:
            st.markdown("### NeuroDigits")
            st.caption("ANN from Scratch (NumPy)")

        st.markdown("---")
        page = st.radio(
            "Navigation",
            [
                "Home",
                "Dataset Explorer",
                "Train Model",
                "Digit Recognition",
                "Performance Analytics",
                "About Project",
            ],
        )

        st.markdown("---")
        theme_toggle = st.toggle("Dark Mode", value=(st.session_state.theme == "dark"))
        st.session_state.theme = "dark" if theme_toggle else "light"

        st.markdown("---")
        model_ref: NeuroDigitsNN = st.session_state.model
        st.caption(f"**Model:** {'Trained' if model_ref.is_trained else 'Untrained'}")
        st.caption(f"**Source:** {st.session_state.model_source}")

    theme = st.session_state.theme
    inject_theme_css(theme)

    if page == "Home":
        page_home(theme)
    elif page == "Dataset Explorer":
        page_dataset_explorer(theme)
    elif page == "Train Model":
        page_train_model(theme)
    elif page == "Digit Recognition":
        page_digit_recognition(theme)
    elif page == "Performance Analytics":
        page_performance_analytics(theme)
    elif page == "About Project":
        page_about(theme)


if __name__ == "__main__":
    main()
