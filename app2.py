import os
import re
import base64

import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
from streamlit_option_menu import option_menu
from fpdf import FPDF
import pandas as pd


# =========================
# App Config
# =========================
st.set_page_config(page_title="Alzheimer Detection", layout="wide")


# =========================
# Optional MySQL (does NOT block the app)
# =========================
USE_DB = False
mydb = None
mycursor = None

try:
    import mysql.connector  # optional
    mydb = mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="Alzheimers",
    )
    mycursor = mydb.cursor()
    USE_DB = True
except Exception as err:
    USE_DB = False
    print("Database disabled (MySQL not available):", err)


# =========================
# Page style
# =========================
st.markdown(
    """
<style>
    button.step-up {display: none;}
    button.step-down {display: none;}
    div[data-baseweb] {border-radius: 8px;}
</style>
""",
    unsafe_allow_html=True,
)


# =========================
# Background helper (Base64)
# =========================
def get_base64(bin_file: str) -> str:
    with open(bin_file, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()


def set_background(image_path: str):
    try:
        bin_str = get_base64(image_path)
        page_bg_img = f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{bin_str}");
            background-position: center;
            background-size: cover;
        }}
        </style>
        """
        st.markdown(page_bg_img, unsafe_allow_html=True)
    except Exception as e:
        print("Background not set:", e)


set_background("./images/bg3.png")


# =========================
# Paths
# =========================
APP_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(APP_DIR, "model.h5")         # CNN current (file)
MOBILENET_PATH = os.path.join(APP_DIR, "models", "mobilenetv2") # MobileNetV2 (SavedModel folder)



# =========================
# Debug (optional)
# =========================
with st.expander("Debug (optional)"):
    st.write("App folder:", APP_DIR)
    st.write("Looking for model at:", MODEL_PATH)
    st.write("Looking for MobileNetV2 at:", MOBILENET_PATH)
    st.write("MySQL enabled:", USE_DB)
    st.write("model.h5 exists:", os.path.exists(MODEL_PATH))
    st.write("mobilenetv2 folder exists:", os.path.isdir(MOBILENET_PATH))


# =========================
# Load models (cache)
# =========================
@st.cache_resource
def load_main_model(model_path: str):
    # CNN model saved as .h5
    return tf.keras.models.load_model(model_path, compile=False)


@st.cache_resource
def load_mobilenet_model(model_path: str):
    # MobileNetV2 saved as SavedModel folder -> load with compile=False to avoid TFOpLambda issues
    return tf.keras.models.load_model(model_path, compile=False)


# Main model required
if not os.path.exists(MODEL_PATH):
    st.error("model.h5 not found. Put model.h5 next to app2.py")
    st.stop()

model = load_main_model(MODEL_PATH)

# Optional compare model
mobilenet_model = None
if os.path.isdir(MOBILENET_PATH):
    try:
        mobilenet_model = load_mobilenet_model(MOBILENET_PATH)
    except Exception as e:
        mobilenet_model = None
        st.warning(f"mobilenetv2 موجود لكن لم يتم تحميله. السبب: {e}")


# =========================
# Class labels
# =========================
class_labels = [
    "Mild Demented",
    "Moderate Demented",
    "Non Demented",
    "Very Mild Demented",
]


# =========================
# Helpers
# =========================
def preprocess_image(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize((176, 176))
    arr = np.array(image) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def softmax_stable(x: np.ndarray):
    x = x.astype(np.float32)
    x = x - np.max(x)
    ex = np.exp(x)
    s = float(np.sum(ex))
    if s == 0:
        return np.ones_like(x) / len(x)
    return ex / s


def normalize_probs(pred_vec: np.ndarray):
    pred_vec = pred_vec.astype(float)
    # if logits -> softmax, else normalize
    if np.any(pred_vec < 0) or not (0.9 <= float(pred_vec.sum()) <= 1.1):
        probs = softmax_stable(pred_vec)
    else:
        s = float(pred_vec.sum())
        probs = pred_vec / s if s != 0 else np.ones_like(pred_vec) / len(pred_vec)
    return probs


def validate_phone_number(phone_number):
    pattern = r"^\d{10}$"
    contact = re.match(pattern, str(phone_number))
    if not contact:
        st.error("Please enter a 10 digit number!")
        return False
    return True


def validate_name(name):
    if not all(char.isalpha() or char.isspace() for char in name):
        st.error("Name should not contain numbers or special character.")
        return False
    return True


def validate_input(name, age, contact, file):
    if not name:
        st.error("Please enter the patients name!")
        return False
    if not age:
        st.error("Please enter your age!")
        return False
    if not contact:
        st.error("Please enter your contact number!")
        return False
    if not file:
        st.error("Please upload the MRI Scan!")
        return False
    return True


def insert_data(name, age, gender, contact, prediction):
    if not USE_DB:
        return
    try:
        sql = """
        INSERT INTO predictions (Patient_Name, Age, Gender, Contact, Prediction)
        VALUES (%s, %s, %s, %s, %s)
        """
        val = (name, age, gender, contact, prediction)
        mycursor.execute(sql, val)
        mydb.commit()
    except Exception as err:
        print("DB insert error:", err)


def create_download_link(val: bytes, filename: str):
    b64 = base64.b64encode(val).decode()
    return f'<a href="data:application/octet-stream;base64,{b64}" download="{filename}.pdf">Download file</a>'


# =========================
# Session State init (prevent disappearing data)
# =========================
for k in ["name", "age", "gender", "contact", "image", "cnn_probs", "cnn_idx", "mb_probs", "mb_idx"]:
    if k not in st.session_state:
        st.session_state[k] = None


# =========================
# Navigation
# =========================
selected = option_menu(
    menu_title=None,
    options=["Home", "Alzhiemer Detection", "About US"],
    icons=["house", "book", "envelope"],
    menu_icon="cast",
    default_index=1,
    orientation="horizontal",
)


# =========================
# Pages
# =========================
def page_home():
    st.title("Alzheimer's Disease")
    st.write(
        "Alzheimer disease is the most common type of dementia. "
        "It is a progressive disease beginning with mild memory loss and possibly leading "
        "to loss of the ability to carry on a conversation and respond to the environment. "
        "Alzheimer disease involves parts of the brain that control thought, memory, and language."
    )
    st.write("Using this website, you can classify an MRI scan according to four stages.")
    st.write("1. Mild Demented")
    st.write("2. Very Mild Demented")
    st.write("3. Moderate Demented")
    st.write("4. Non Demented")


def page_about():
    st.title("Welcome!")
    st.write(
        "This web app uses CNN (and optional MobileNetV2 comparison) to classify Alzheimer stages from MRI scans. "
        "It is an academic mini project."
    )


def render_prediction_block(title: str, probs: np.ndarray, idx: int):
    top_prob = float(probs[idx]) * 100
    st.success(f"{title}: {class_labels[idx]} — {top_prob:.2f}%")

    order = np.argsort(probs)[::-1]
    top1, top2 = int(order[0]), int(order[1])

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Top-1", class_labels[top1], f"{probs[top1]*100:.2f}%")
    with c2:
        st.metric("Top-2", class_labels[top2], f"{probs[top2]*100:.2f}%")

    st.subheader("Prediction Confidence (All Classes)")
    df_probs = pd.DataFrame({"Class": class_labels, "Probability": probs}).sort_values("Probability", ascending=False)
    st.dataframe(df_probs, use_container_width=True)
    st.bar_chart(df_probs.set_index("Class")["Probability"])


def page_detection():
    st.title("Alzheimer Detection Web App")
    st.write("Please enter your personal details along with MRI scan.")

    with st.form(key="myform", clear_on_submit=False):
        name = st.text_input("Name", value=st.session_state["name"] or "")
        age = st.number_input("Age", min_value=1, max_value=150, value=int(st.session_state["age"] or 40))
        gender = st.radio(
            "Gender",
            ("Male", "Female", "Other"),
            index=("Male", "Female", "Other").index(st.session_state["gender"] or "Male"),
        )
        contact = st.text_input("Contact Number", value=st.session_state["contact"] or "")
        file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
        submit = st.form_submit_button("Submit")

    if submit:
        if (
            file is not None
            and validate_input(name, age, contact, file)
            and validate_phone_number(contact)
            and validate_name(name)
        ):
            st.success("Your personal information has been recorded.")

            image = Image.open(file)

            st.session_state["name"] = name
            st.session_state["age"] = int(age)
            st.session_state["gender"] = gender
            st.session_state["contact"] = contact
            st.session_state["image"] = image

            x = preprocess_image(image)

            # CNN prediction
            cnn_pred = model.predict(x, verbose=0)[0]
            cnn_probs = normalize_probs(cnn_pred)
            cnn_idx = int(np.argmax(cnn_probs))

            st.session_state["cnn_probs"] = cnn_probs
            st.session_state["cnn_idx"] = cnn_idx

            # MobileNetV2 prediction (optional)
            if mobilenet_model is not None:
                mb_pred = mobilenet_model.predict(x, verbose=0)[0]
                mb_probs = normalize_probs(mb_pred)
                mb_idx = int(np.argmax(mb_probs))
                st.session_state["mb_probs"] = mb_probs
                st.session_state["mb_idx"] = mb_idx
            else:
                st.session_state["mb_probs"] = None
                st.session_state["mb_idx"] = None

            insert_data(name, age, gender, contact, class_labels[cnn_idx])

    # Persistent render
    if st.session_state["image"] is not None:
        st.image(st.session_state["image"], caption="Uploaded Image", width=240)
        st.write("Name:", st.session_state["name"])
        st.write("Age:", st.session_state["age"])
        st.write("Gender:", st.session_state["gender"])
        st.write("Contact:", st.session_state["contact"])
        st.divider()

    # Option 2: Comparison
    st.subheader("Model Comparison (Option 2)")

    if st.session_state["cnn_probs"] is None:
        st.info("قم برفع صورة واضغط Submit لعرض المقارنة.")
        if mobilenet_model is None:
            st.warning("mobilenetv2 غير موجود. ضع مجلد mobilenetv2 بجانب app2.py لتفعيل المقارنة.")
        return

    colA, colB = st.columns(2)
    with colA:
        render_prediction_block("CNN (Current)", st.session_state["cnn_probs"], st.session_state["cnn_idx"])
    with colB:
        if mobilenet_model is None or st.session_state["mb_probs"] is None:
            st.warning("mobilenetv2 not loaded. Put folder mobilenetv2 next to app2.py to enable comparison.")
        else:
            render_prediction_block("MobileNetV2", st.session_state["mb_probs"], st.session_state["mb_idx"])

    st.subheader("Quick Comparison Table")
    cnn_params = int(model.count_params())
    cnn_top1 = float(st.session_state["cnn_probs"][st.session_state["cnn_idx"]])

    rows = [{
        "Model": "CNN (Current)",
        "Params": cnn_params,
        "Top-1 Class": class_labels[st.session_state["cnn_idx"]],
        "Top-1 Prob": f"{cnn_top1*100:.2f}%"
    }]

    if mobilenet_model is not None and st.session_state["mb_probs"] is not None:
        mb_params = int(mobilenet_model.count_params())
        mb_top1 = float(st.session_state["mb_probs"][st.session_state["mb_idx"]])
        rows.append({
            "Model": "MobileNetV2",
            "Params": mb_params,
            "Top-1 Class": class_labels[st.session_state["mb_idx"]],
            "Top-1 Prob": f"{mb_top1*100:.2f}%"
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    # PDF Export
    st.subheader("Export")
    export_as_pdf = st.button("Export Report (PDF)")

    if export_as_pdf and st.session_state["image"] is not None:
        pdf = FPDF()
        pdf.add_page()

        pdf.set_draw_color(0, 0, 0)
        pdf.set_line_width(1)
        pdf.rect(5.0, 5.0, 200.0, 287.0, "D")

        pdf.set_font("Times", "B", 20)
        pdf.cell(200, 16, "Alzheimer Detection Report", 0, 1, "C")

        pdf.set_font("Arial", "B", 13)
        pdf.cell(200, 10, "Patient Details", 0, 1)

        pdf.set_font("Arial", "", 11)
        pdf.cell(200, 8, f"Name: {st.session_state['name']}", 0, 1)
        pdf.cell(200, 8, f"Age: {st.session_state['age']}", 0, 1)
        pdf.cell(200, 8, f"Gender: {st.session_state['gender']}", 0, 1)
        pdf.cell(200, 8, f"Contact: {st.session_state['contact']}", 0, 1)

        tmp_png = os.path.join(APP_DIR, "uploaded_image.png")
        try:
            st.session_state["image"].convert("RGBA").save(tmp_png, "PNG")
            pdf.ln(2)
            pdf.set_font("Arial", "B", 12)
            pdf.cell(200, 8, "MRI scan:", 0, 1)
            pdf.image(tmp_png, x=40, y=70, w=60, h=60)
        except Exception as e:
            print("PDF image error:", e)

        pdf.ln(70)

        idx = int(st.session_state["cnn_idx"])
        probs = st.session_state["cnn_probs"]
        pdf.set_font("Arial", "B", 13)
        pdf.cell(200, 10, f"CNN Prediction: {class_labels[idx]} ({probs[idx]*100:.2f}%)", 0, 1)

        if mobilenet_model is not None and st.session_state["mb_probs"] is not None:
            midx = int(st.session_state["mb_idx"])
            mprobs = st.session_state["mb_probs"]
            pdf.set_font("Arial", "B", 13)
            pdf.cell(200, 10, f"MobileNetV2 Prediction: {class_labels[midx]} ({mprobs[midx]*100:.2f}%)", 0, 1)

        pdf.set_font("Arial", "", 10)
        pdf.multi_cell(
            190,
            6,
            "Note: This output is generated by an AI model for educational purposes and is not a medical diagnosis. "
            "For clinical decisions, please consult a qualified healthcare professional.",
        )

        html = create_download_link(pdf.output(dest="S").encode("latin-1"), "report")
        st.markdown(html, unsafe_allow_html=True)


# =========================
# Run selected page
# =========================
if selected == "Home":
    page_home()
elif selected == "About US":
    page_about()
else:
    page_detection()
