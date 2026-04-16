import streamlit as st

from pipelines.image_pipeline import image_pipeline
from pipelines.pahaw_pipeline import predict_pahaw

st.title("Parkinson's Detection System")

st.header("Image Input")
image_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

st.header("Handwriting Tasks")
task_files = {}
for task_id in range(1, 9):
    task_files[f"task{task_id}"] = st.file_uploader(
        f"Upload Task {task_id}",
        type=["svc"],
        key=f"task{task_id}",
    )

if st.button("Run Prediction"):
    if not image_file and not any(task_files.values()):
        st.warning("Upload an image or at least one task file before running prediction.")
    else:
        st.subheader("Results")

        if image_file:
            try:
                with st.spinner("Processing image..."):
                    image_result = image_pipeline(image_file)

                st.write(
                    "Image Result:",
                    "Parkinson's Detected" if image_result["prediction"] == 1 else "Healthy",
                )
                st.write(f"Image Confidence: {image_result['confidence']:.4f}")
            except Exception as exc:
                st.error(f"Image error: {exc}")

        selected_task_files = {task_name: uploaded for task_name, uploaded in task_files.items() if uploaded is not None}
        if selected_task_files:
            try:
                with st.spinner("Processing handwriting tasks..."):
                    pahaw_result = predict_pahaw(selected_task_files)

                st.write(
                    "Pahaw Result:",
                    "Parkinson's Detected" if pahaw_result["prediction"] == 1 else "Healthy",
                )
                st.write(f"Pahaw Confidence: {pahaw_result['confidence']:.4f}")
            except Exception as exc:
                st.error(f"Pahaw error: {exc}")