import os

import tempfile

from collections import Counter

from pathlib import Path



import pandas as pd

import streamlit as st

from PIL import Image

from ultralytics import YOLO





# ============================================================

# PAGE CONFIGURATION

# ============================================================



st.set_page_config(

    page_title="AI Electronic Device Sorting System",

    page_icon="♻️",

    layout="wide",

)





# ============================================================

# PATHS

# ============================================================



# Always resolve files relative to app.py.

# Therefore best.pt can be kept at:

# C:\Users\bosco\Desktop\DL\best.pt



APP_DIR = Path(__file__).resolve().parent

MODEL_PATH = APP_DIR / "ewaste_yolov8_best.pt"





# ============================================================

# CUSTOM CSS

# ============================================================



st.markdown(

    """

    <style>

    .main-title {

        font-size: 36px;

        font-weight: 700;

        text-align: center;

        margin-bottom: 5px;

    }



    .subtitle {

        text-align: center;

        color: #666;

        font-size: 18px;

        margin-bottom: 25px;

    }



    .metric-card {

        padding: 18px;

        border-radius: 10px;

        text-align: center;

        background-color: #f4f6f8;

        margin-bottom: 10px;

    }



    .status-active {

        color: #15803d;

        font-weight: 700;

    }



    .section-box {

        padding: 15px;

        border-radius: 10px;

        background-color: #f7f9fb;

        margin-bottom: 15px;

    }

    </style>

    """,

    unsafe_allow_html=True,

)





# ============================================================

# TITLE

# ============================================================



st.markdown(

    '<div class="main-title">AI Electronic Device Sorting System</div>',

    unsafe_allow_html=True,

)



st.markdown(

    '<div class="subtitle">'

    "YOLOv8-based electronic device detection and conveyor-belt sorting simulation"

    "</div>",

    unsafe_allow_html=True,

)





# ============================================================

# LOAD MODEL

# ============================================================



if not MODEL_PATH.exists():

    st.error(

        f"Trained model not found:\n\n`{MODEL_PATH}`\n\n"

        "Place your trained `best.pt` file in the same folder as `app.py`."

    )

    st.stop()





@st.cache_resource

def load_model(model_path):

    return YOLO(str(model_path))





try:

    model = load_model(MODEL_PATH)

except Exception as e:

    st.error(f"Unable to load the YOLO model:\n\n{e}")

    st.stop()





# ============================================================

# APPLICATION-LEVEL SORTING CATEGORIES

# ============================================================



# These categories are NOT predictions made by YOLO.

# YOLO predicts the original dataset class. This mapping represents

# how a real application could group detected devices for sorting.



CATEGORY_MAP = {

    "laptop": "Small Electronics",

    "mobile phone": "Small Electronics",

    "mobile_phone": "Small Electronics",

    "phone": "Small Electronics",

    "tablet": "Small Electronics",



    "keyboard": "Computer Peripherals",

    "mouse": "Computer Peripherals",

    "computer mouse": "Computer Peripherals",



    "monitor": "Display Devices",

    "television": "Display Devices",

    "tv": "Display Devices",



    "microwave": "Kitchen Appliances",

    "oven": "Kitchen Appliances",



    "refrigerator": "Large Appliances",

    "washing machine": "Large Appliances",



    "printer": "Office Electronics",

}





def get_category(class_name):

    """Map a detected YOLO class to an application-level category."""

    name = str(class_name).lower().strip()

    return CATEGORY_MAP.get(name, "Other Electronic Devices")





# ============================================================

# SIDEBAR

# ============================================================



st.sidebar.header("System Controls")



confidence = st.sidebar.slider(

    "Detection Confidence",

    min_value=0.05,

    max_value=0.95,

    value=0.20,

    step=0.05,

)



image_size = st.sidebar.selectbox(

    "Inference Image Size",

    [416, 512, 640, 800, 960],

    index=2,

)



iou_threshold = st.sidebar.slider(

    "IoU Threshold",

    min_value=0.30,

    max_value=0.90,

    value=0.70,

    step=0.05,

)



st.sidebar.markdown("---")

st.sidebar.write("Model Information")

st.sidebar.write("Model: YOLOv8")

st.sidebar.write(f"Number of Classes: {len(model.names)}")

st.sidebar.write(f"Model File: `{MODEL_PATH.name}`")



st.sidebar.markdown(

    '<p class="status-active">● SYSTEM READY</p>',

    unsafe_allow_html=True,

)





# ============================================================

# HELPER FUNCTION

# ============================================================



def run_detection(image, confidence_value, image_size_value, iou_value):

    """Run YOLO on a PIL image and return the result."""

    temp_path = None



    try:

        with tempfile.NamedTemporaryFile(

            delete=False,

            suffix=".jpg",

        ) as temp_file:

            image.save(temp_file.name)

            temp_path = temp_file.name



        results = model.predict(

            source=temp_path,

            conf=confidence_value,

            imgsz=image_size_value,

            iou=iou_value,

            max_det=100,

            verbose=False,

        )



        return results[0]



    finally:

        if temp_path and os.path.exists(temp_path):

            os.remove(temp_path)





def extract_detections(result):

    """Convert YOLO result boxes into a DataFrame."""

    detections = []



    if result.boxes is None:

        return pd.DataFrame()



    for i in range(len(result.boxes)):

        class_id = int(result.boxes.cls[i].item())

        score = float(result.boxes.conf[i].item())

        class_name = model.names[class_id]



        x1, y1, x2, y2 = result.boxes.xyxy[i].tolist()



        detections.append(

            {

                "Device": class_name,

                "Confidence": round(score * 100, 2),

                "Sorting Category": get_category(class_name),

                "X1": round(x1),

                "Y1": round(y1),

                "X2": round(x2),

                "Y2": round(y2),

            }

        )



    return pd.DataFrame(detections)





# ============================================================

# TABS

# ============================================================



tab1, tab2, tab3 = st.tabs(

    [

        "Single Image Detection",

        "Conveyor Simulation",

        "Model Information",

    ]

)





# ============================================================

# TAB 1 — SINGLE IMAGE DETECTION

# ============================================================



with tab1:



    st.header("1. Conveyor Belt Camera Input")



    uploaded_file = st.file_uploader(

        "Upload an image captured by the simulated conveyor-belt camera",

        type=["png", "jpg", "jpeg", "webp"],

        key="single_image",

    )



    if uploaded_file is not None:



        image = Image.open(uploaded_file).convert("RGB")



        with st.spinner("YOLOv8 is detecting electronic devices..."):

            result = run_detection(

                image,

                confidence,

                image_size,

                iou_threshold,

            )



        col1, col2 = st.columns(2)



        with col1:

            st.subheader("Camera Input")

            st.image(

                image,

                use_container_width=True,

            )



        with col2:

            st.subheader("YOLOv8 Detection")

            st.image(

                result.plot(),

                use_container_width=True,

            )



        df = extract_detections(result)



        st.header("2. Detection Results")



        if df.empty:



            st.warning(

                "No objects were detected at the selected confidence "

                "threshold. Try lowering the confidence value."

            )



        else:



            total_objects = len(df)

            unique_devices = df["Device"].nunique()

            average_confidence = df["Confidence"].mean()



            c1, c2, c3 = st.columns(3)



            c1.metric("Total Devices", total_objects)

            c2.metric("Device Types", unique_devices)

            c3.metric(

                "Average Confidence",

                f"{average_confidence:.1f}%",

            )



            st.subheader("Detected Devices")



            st.dataframe(

                df[

                    [

                        "Device",

                        "Confidence",

                        "Sorting Category",

                    ]

                ],

                use_container_width=True,

                hide_index=True,

            )



            st.header("3. Automated Sorting Decision")



            st.info(

                "YOLOv8 identifies the electronic device. "

                "The application layer then maps that device to a "

                "predefined sorting category."

            )



            category_counts = Counter(df["Sorting Category"])



            # Virtual bins

            st.subheader("Virtual Sorting Bins")



            categories = list(category_counts.items())

            number_of_columns = min(max(len(categories), 1), 4)

            cols = st.columns(number_of_columns)



            for index, (category, count) in enumerate(categories):

                with cols[index % number_of_columns]:

                    st.markdown(

                        f"""

                        <div class="metric-card">

                            <h3>{category}</h3>

                            <h1>{count}</h1>

                            <p>Devices assigned</p>

                        </div>

                        """,

                        unsafe_allow_html=True,

                    )



            st.subheader("Sorting Distribution")



            category_df = pd.DataFrame(

                category_counts.items(),

                columns=["Category", "Count"],

            )



            chart_col, table_col = st.columns([2, 1])



            with chart_col:

                st.bar_chart(

                    category_df.set_index("Category")

                )



            with table_col:

                st.dataframe(

                    category_df,

                    use_container_width=True,

                    hide_index=True,

                )



            st.header("4. Conveyor Processing Log")



            log_df = df[

                [

                    "Device",

                    "Confidence",

                    "Sorting Category",

                ]

            ].copy()



            log_df.insert(

                0,

                "Process ID",

                range(1, len(log_df) + 1),

            )



            log_df.insert(

                1,

                "Status",

                "SORTED",

            )



            st.dataframe(

                log_df,

                use_container_width=True,

                hide_index=True,

            )



            st.download_button(

                "Download Detection Report",

                data=df.to_csv(index=False),

                file_name="device_detection_report.csv",

                mime="text/csv",

            )





# ============================================================

# TAB 2 — CONVEYOR SIMULATION

# ============================================================



with tab2:



    st.header("Conveyor Belt Simulation")



    st.write(

        "Upload multiple test images to simulate consecutive frames "

        "captured by a camera above a moving conveyor belt."

    )



    simulation_files = st.file_uploader(

        "Upload conveyor-belt frames",

        type=["png", "jpg", "jpeg", "webp"],

        accept_multiple_files=True,

        key="simulation_images",

    )



    if simulation_files:



        st.write(

            f"Frames loaded: **{len(simulation_files)}**"

        )



        if st.button(

            "▶ Start Conveyor Simulation",

            type="primary",

        ):



            progress = st.progress(0)

            all_detections = []



            for frame_number, uploaded in enumerate(

                simulation_files,

                start=1,

            ):



                frame = Image.open(uploaded).convert("RGB")



                with st.spinner(

                    f"Processing conveyor frame {frame_number}..."

                ):

                    result = run_detection(

                        frame,

                        confidence,

                        image_size,

                        iou_threshold,

                    )



                st.markdown(

                    f"### Frame {frame_number}: `{uploaded.name}`"

                )



                image_col, detection_col = st.columns(2)



                with image_col:

                    st.image(

                        frame,

                        caption="Camera Frame",

                        use_container_width=True,

                    )



                with detection_col:

                    st.image(

                        result.plot(),

                        caption="YOLOv8 Detection",

                        use_container_width=True,

                    )



                frame_df = extract_detections(result)



                if not frame_df.empty:



                    frame_df.insert(

                        0,

                        "Frame",

                        frame_number,

                    )



                    frame_df["Status"] = "SORTED"



                    all_detections.append(frame_df)



                progress.progress(

                    frame_number / len(simulation_files)

                )



            st.success("Conveyor simulation completed.")



            if all_detections:



                simulation_df = pd.concat(

                    all_detections,

                    ignore_index=True,

                )



                total = len(simulation_df)

                average_confidence = simulation_df[

                    "Confidence"

                ].mean()



                category_count = simulation_df[

                    "Sorting Category"

                ].nunique()



                c1, c2, c3 = st.columns(3)



                c1.metric(

                    "Devices Processed",

                    total,

                )



                c2.metric(

                    "Sorting Categories",

                    category_count,

                )



                c3.metric(

                    "Average Confidence",

                    f"{average_confidence:.1f}%",

                )



                st.subheader(

                    "Conveyor Processing Results"

                )



                st.dataframe(

                    simulation_df[

                        [

                            "Frame",

                            "Device",

                            "Confidence",

                            "Sorting Category",

                            "Status",

                        ]

                    ],

                    use_container_width=True,

                    hide_index=True,

                )



                st.subheader(

                    "Overall Sorting Distribution"

                )



                counts = simulation_df[

                    "Sorting Category"

                ].value_counts()



                st.bar_chart(counts)



                st.download_button(

                    "Download Conveyor Report",

                    data=simulation_df.to_csv(index=False),

                    file_name="conveyor_sorting_report.csv",

                    mime="text/csv",

                )



            else:



                st.warning(

                    "No objects were detected in the uploaded frames."

                )





# ============================================================

# TAB 3 — MODEL INFORMATION

# ============================================================



with tab3:



    st.header("Model Information")



    st.write(

        "This application uses your trained YOLOv8 model saved as "

        "`best.pt`."

    )



    st.write(

        f"**Model path:** `{MODEL_PATH}`"

    )



    st.write(

        f"**Number of classes:** {len(model.names)}"

    )



    st.subheader("Classes Learned by the Model")



    class_df = pd.DataFrame(

        {

            "Class ID": list(model.names.keys()),

            "Class Name": list(model.names.values()),

        }

    )



    st.dataframe(

        class_df,

        use_container_width=True,

        hide_index=True,

    )



    st.subheader("System Workflow")



    st.code(

        """Camera / Conveyor Belt

          ↓

      Image Frame

          ↓

        YOLOv8

          ↓

    Object Detection

          ↓

Class + Bounding Box + Confidence

          ↓

     Sorting Logic

          ↓

Application-Level Category

          ↓

Virtual Sorting Bin / Report""",

        language="text",

    )



    st.info(

        "YOLOv8 performs object detection. The application layer "

        "uses the detected class to simulate sorting and reporting. "

        "The prototype does not determine the physical recyclability "

        "or hazardous-material composition of an object."

    )