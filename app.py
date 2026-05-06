import streamlit as st

from pipelines.aggregation import aggregate_results
from pipelines.audio_pipeline import audio_pipeline
from pipelines.image_pipeline import image_pipeline
from pipelines.pahaw_pipeline import predict_pahaw

st.set_page_config(page_title="Parkinson's Detection System", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .result-positive {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 30px;
        border-radius: 15px;
        color: white;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
    }
    .result-negative {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 30px;
        border-radius: 15px;
        color: white;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

st.title("Parkinson's Detection System")
st.markdown("---")

col1, col2 = st.columns([1, 2])
with col1:
    st.header("📋 Input Data")
    
with col2:
    st.write("")

col_img, col_task, col_audio = st.columns(3)

with col_img:
    st.subheader("🖼️ Image")
    image_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"], key="image")

with col_task:
    st.subheader("✍️ Handwriting")
    task_files = {}
    for task_id in range(1, 9):
        uploaded = st.file_uploader(
            f"Task {task_id}",
            type=["svc"],
            key=f"task{task_id}",
        )
        if uploaded:
            task_files[f"task{task_id}"] = uploaded

with col_audio:
    st.subheader("🎤 Audio")
    audio_file = st.file_uploader("Upload Audio", type=["wav"], key="audio")

st.markdown("---")

if st.button("🔍 Analyze", use_container_width=True):
    if not image_file and not any(task_files.values()) and audio_file is None:
        st.error("⚠️ Please upload at least one input (image, handwriting task, or audio)")
    else:
        st.markdown("### Processing Results")
        
        results_data = {}
        progress_bar = st.progress(0)
        
        if image_file:
            try:
                with st.spinner("Processing image..."):
                    image_result = image_pipeline(image_file)
                results_data["image"] = image_result
                progress_bar.progress(33)
            except Exception as exc:
                st.error(f"Image processing error: {exc}")

        selected_task_files = {task_name: uploaded for task_name, uploaded in task_files.items() if uploaded is not None}
        if selected_task_files:
            try:
                with st.spinner("Processing handwriting tasks..."):
                    pahaw_result = predict_pahaw(selected_task_files)
                results_data["pahaw"] = pahaw_result
                progress_bar.progress(66)
            except Exception as exc:
                st.error(f"Handwriting processing error: {exc}")

        if audio_file:
            try:
                with st.spinner("Processing audio..."):
                    audio_result = audio_pipeline(audio_file)
                results_data["audio"] = audio_result
                progress_bar.progress(100)
            except Exception as exc:
                st.error(f"Audio processing error: {exc}")

        progress_bar.empty()
        
        if results_data:
            st.markdown("### Confidence Scores")
            
            metric_cols = st.columns(3)
            
            if "image" in results_data:
                with metric_cols[0]:
                    confidence_pct = results_data["image"].get("confidence", 0) * 100
                    st.metric("🖼️ Image", f"{confidence_pct:.1f}%")
            
            if "pahaw" in results_data:
                with metric_cols[1]:
                    confidence_pct = results_data["pahaw"].get("confidence", 0) * 100
                    st.metric("✍️ Handwriting", f"{confidence_pct:.1f}%")
            
            if "audio" in results_data:
                with metric_cols[2]:
                    confidence_pct = results_data["audio"].get("confidence", 0) * 100
                    st.metric("🎤 Audio", f"{confidence_pct:.1f}%")
            
            st.markdown("---")
            
            st.markdown("### Final Analysis")
            
            try:
                combined_result = aggregate_results(
                    results_data.get("image"),
                    results_data.get("pahaw"),
                    results_data.get("audio"),
                )
                
                final_prediction = combined_result.get("prediction", 0)
                final_confidence = combined_result.get("confidence", 0)
                
                if final_prediction == 1:
                    st.markdown(f"""
                    <div class="result-positive">
                    ⚠️ Parkinson Detected<br>
                    <small>Confidence: {final_confidence*100:.1f}%</small>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-negative">
                    ✅ No Parkinson Detected<br>
                    <small>Confidence: {final_confidence*100:.1f}%</small>
                    </div>
                    """, unsafe_allow_html=True)
                
                with st.expander("📊 Technical Analysis"):
                    st.write("**Processing Summary:**")
                    if "audio" in results_data:
                        audio_res = results_data["audio"]
                        num_windows = len([w for w in results_data.get("audio", {}).get("windows", [])])
                        st.write(f"- Audio segments processed: {num_windows if 'windows' in results_data.get('audio', {}) else 'N/A'}")
                        st.write(f"- Numerical confidence: {audio_res.get('numerical_confidence', 0)*100:.1f}%")
                        st.write(f"- Graphical confidence: {audio_res.get('graphical_confidence', 0)*100:.1f}%")
                    
                    st.write("\n**Model Sources:**")
                    if len(results_data) > 1:
                        for modality in results_data.keys():
                            st.write(f"- {modality.title()}: {results_data[modality].get('source', 'Unknown').title()}")
            
            except Exception as exc:
                st.error(f"Analysis aggregation error: {exc}")
