import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image
from model.inference import predict_image, checkpoint_status
from model.palette import CLASS_NAMES, COLORS
from utils.history import add_record, get_history

# Test-set IoU of model/best.pth, in CLASS_NAMES order
TEST_IOU = [0.804, 0.778, 0.578, 0.450, 0.433, 0.561, 0.572, 0.706, 0.213, 0.769, 0.423]
TEST_MIOU = 0.571

st.set_page_config(page_title="Aerial Damage Intelligence", page_icon="🛰️", layout="wide")
st.markdown("""
<style>
.stApp{background:#0b1020;color:#e8edf7}
[data-testid="stSidebar"]{background:#10182b;border-right:1px solid #263650}
.block-container{max-width:1500px;padding-top:1.8rem}
.hero{padding:1.55rem 1.7rem;border:1px solid #263650;border-radius:18px;background:linear-gradient(120deg,#14233b,#101629 65%,#10313a)}
.eyebrow{color:#73d7d0;letter-spacing:.16em;font-size:.72rem;font-weight:700}
.muted{color:#9baac2}
div[data-testid="stMetric"]{background:#111b2e;border:1px solid #263650;padding:13px;border-radius:13px}
</style>
""", unsafe_allow_html=True)

status, status_message = checkpoint_status()
with st.sidebar:
    st.markdown("## 🛰️ Aerial Intelligence")
    st.caption("DRONE DAMAGE ASSESSMENT")
    page = st.radio("WORKSPACE", ["Overview", "New Assessment", "Model Evaluation", "Assessment History"])
    st.divider()
    st.caption("MODEL STATUS")
    if status:
        st.success("Checkpoint detected")
    else:
        st.warning("Checkpoint not found")
    st.caption(status_message)

if page == "Overview":
    st.markdown('<div class="hero"><div class="eyebrow">GEOSPATIAL ANALYSIS PLATFORM</div><h1>Drone-Based Damage Assessment</h1><p class="muted">Pixel-level semantic segmentation of aerial imagery using a U-Net with a ResNet-34 encoder, trained on RescueNet.</p></div>', unsafe_allow_html=True)
    st.write("")
    a,b,c = st.columns(3)
    a.metric("Model architecture", "U-Net · ResNet-34")
    b.metric("Segmentation classes", "11")
    c.metric("Test mIoU", f"{TEST_MIOU:.1%}")
    st.subheader("Assessment workflow")
    x,y,z = st.columns(3)
    x.markdown("### 01 · Upload"); x.caption("Upload a JPG, JPEG or PNG drone image.")
    y.markdown("### 02 · Predict"); y.caption("Run the trained model on the image.")
    z.markdown("### 03 · Analyse"); z.caption("Inspect the predicted mask, overlay and class distribution.")
    if not status:
        st.warning("Place best.pth in the model/ folder to enable live inference.")
    st.caption("Test mIoU measures accuracy on the RescueNet test set at 1024 × 1024. It is not a confidence score for a single prediction.")

elif page == "New Assessment":
    st.title("New damage assessment")
    st.caption("Upload a drone image and generate a semantic segmentation prediction.")
    uploaded = st.file_uploader("Choose an aerial image", type=["jpg","jpeg","png"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        left,right = st.columns([1.25,1])
        with left:
            st.markdown("#### Input image")
            st.image(image, width="stretch")
            st.caption(f"Original dimensions: {image.width} × {image.height}")
        with right:
            st.markdown("#### Assessment details")
            st.write(f"**File:** {uploaded.name}")
            st.write("**Model:** U-Net · ResNet-34 · 11 classes")
            st.write("**Model input:** 1024 × 1024 RGB")
            if st.button("Run damage assessment", type="primary", width="stretch", disabled=not status):
                try:
                    with st.spinner("Running segmentation..."):
                        result = predict_image(image)
                        st.session_state["latest_result"] = {
                            "filename": uploaded.name, "original": image,
                            "mask": result["mask"], "overlay": result["overlay"],
                            "summary": result["summary"]
                        }
                        add_record(uploaded.name, image.size, result["summary"])
                    st.success("Prediction generated.")
                except Exception as e:
                    st.error(f"Inference failed: {e}")
    elif not status:
        st.info("Upload preview is available, but prediction requires the trained checkpoint file.")

    result = st.session_state.get("latest_result")
    if result:
        st.divider()
        st.subheader("Segmentation output")
        st.caption(f"File: {result['filename']}")
        c1,c2,c3 = st.columns(3)
        c1.image(result["original"], caption="Original image", width="stretch")
        c2.image(result["mask"], caption="Predicted segmentation mask", width="stretch")
        c3.image(result["overlay"], caption="Prediction overlay", width="stretch")
        legend = "".join(
            f'<span style="display:inline-block;margin-right:16px">'
            f'<span style="display:inline-block;width:12px;height:12px;margin-right:5px;'
            f'border:1px solid #9baac2;background:rgb{color}"></span>{name}</span>'
            for name, color in zip(CLASS_NAMES, COLORS))
        st.markdown(legend, unsafe_allow_html=True)
        st.warning("Blocked roads are often missed or marked as clear. Verify road access before relying on it.")
        st.subheader("Predicted class distribution")
        df = pd.DataFrame(result["summary"])
        if not df.empty:
            st.dataframe(df, width="stretch", hide_index=True)
            chart = px.bar(df, x="Class", y="Pixel share (%)", color="Class", title="Share of predicted pixels by class")
            chart.update_layout(template="plotly_dark", showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(chart, width="stretch")

elif page == "Model Evaluation":
    st.title("Model evaluation")
    st.caption("Results on the RescueNet test set.")
    st.metric("Mean Intersection over Union (mIoU)", f"{TEST_MIOU:.3f}")
    metrics = pd.DataFrame({"Class": CLASS_NAMES, "IoU": TEST_IOU})
    display = metrics.assign(**{"IoU (%)": metrics["IoU"].map(lambda v: f"{v:.1%}")})
    st.dataframe(display[["Class","IoU (%)"]], width="stretch", hide_index=True)
    fig = px.bar(metrics, x="Class", y="IoU", title="Class-wise Intersection over Union", range_y=[0,1])
    fig.update_layout(template="plotly_dark", xaxis_tickangle=-35, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
    st.warning("Observed limitation: blocked roads (0.213 IoU) are much harder for this model than clear roads (0.706).")
    st.markdown("#### Training configuration")
    st.write("- Architecture: U-Net with ImageNet-pretrained ResNet-34 encoder")
    st.write("- Number of classes: 11")
    st.write("- Images resized to 1024 × 1024, trained on 512 × 512 crops")
    st.write("- Augmentation: rotations and flips")
    st.write("- Optimizer: AdamW, learning rate 0.0003 with cosine schedule")
    st.write("- Loss: cross-entropy + Dice")
    st.write("- Training epochs: 20, batch size 8")
    st.write("- Data: official RescueNet train, validation and test splits")

elif page == "Assessment History":
    st.title("Assessment history")
    history = get_history()
    if history:
        st.dataframe(pd.DataFrame(history), width="stretch", hide_index=True)
    else:
        st.info("No predictions have been generated in this session yet.")
    if st.button("Clear session history"):
        st.session_state["assessment_history"] = []
        st.rerun()
