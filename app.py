import streamlit as st
import whisper
import tempfile
import shutil
import google.generativeai as genai
from google.oauth2 import service_account

# ------------------- FFmpeg check -------------------
# FFmpeg is needed for the whisper library to handle audio files
if not shutil.which("ffmpeg"):
    st.error(
        "❌ FFmpeg not found! Please install FFmpeg and add it to your PATH.\n"
        "Download: https://ffmpeg.org/download.html"
    )
    st.stop()

# ------------------- Google GenAI Setup -------------------
# Use the service account JSON key file to authenticate
SERVICE_ACCOUNT_JSON = "gemini_key.json"
try:
    credentials = service_account.Credentials.from_service_account_file(SERVICE_ACCOUNT_JSON)
    # Configure the API client with the loaded credentials
    genai.configure(credentials=credentials)
    # Initialize the model without passing credentials again
    client = genai.GenerativeModel(model_name="gemini-1.5-pro-latest")
except Exception as e:
    st.error(f"Error configuring Google GenAI: {e}\n"
             f"Please ensure '{SERVICE_ACCOUNT_JSON}' exists and is a valid service account JSON file.")
    st.stop()

# ------------------- Load Whisper -------------------
# The "base" model is small and fast for transcription
@st.cache_resource
def load_whisper_model():
    return whisper.load_model("base")

model = load_whisper_model()

# ------------------- Streamlit UI -------------------
st.set_page_config(layout="wide")

st.title("🚀 PulseBrief - AI Meeting Summarizer & Action Extractor")
st.markdown("Upload your meeting audio (.mp3/.wav) to get a summary and actionable items.")

# Create two columns for a cleaner layout
col1, col2 = st.columns(2)

with col1:
    uploaded_file = st.file_uploader("Upload Audio", type=["mp3", "wav"])
    
    # Custom prompt input field
    custom_prompt = st.text_area(
        "📝 Customize Your Prompt (Optional)",
        "Summarize the following meeting transcript and extract actionable items with priority emojis:",
        height=150
    )

with col2:
    st.header("Results")
    st.markdown("Your summary, actions, and transcript will appear here.")
    # Placeholder for messages
    message_placeholder = st.empty()
    progress_bar_placeholder = st.empty()
    result_placeholder = st.empty()
    download_placeholder = st.empty()

if uploaded_file:
    try:
        # Show progress bar
        progress_bar_placeholder.progress(0)
        message_placeholder.info("Transcribing audio... This may take a few moments.")
        
        # Save uploaded audio to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(uploaded_file.read())
            audio_path = tmp_file.name

        transcription = model.transcribe(audio_path)["text"]
        
        progress_bar_placeholder.progress(50)
        message_placeholder.success("✅ Transcription complete!")

        # ------------------- Generate summary via GenAI -------------------
        message_placeholder.info("Generating summary and action items...")
        
        # Use the custom prompt or the default one
        prompt = f"""
        {custom_prompt}

        {transcription}
        """

        response = client.generate_content(
            prompt,
            generation_config={"max_output_tokens": 500}
        )
        
        progress_bar_placeholder.progress(100)
        message_placeholder.success("✅ Summary and action items generated!")

        # ------------------- Display results -------------------
        with result_placeholder.container():
            st.subheader("📝 Summary & Action Items")
            st.text_area("Summary & Actions", response.text, height=200, disabled=True)
            
            st.subheader("📜 Transcript")
            st.text_area("Full Transcript", transcription, height=200, disabled=True)
        
        download_placeholder.download_button(
            "Download Summary", 
            response.text, 
            file_name="PulseBrief_summary.txt"
        )

    except Exception as e:
        message_placeholder.error(f"An error occurred: {e}")
    finally:
        # Clean up the temporary audio file
        if 'audio_path' in locals():
            shutil.rmtree(audio_path, ignore_errors=True)
