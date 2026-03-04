import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import os

# --- Page Configuration ---
st.set_page_config(
    page_title="🔒 Secure Code Companion",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Better Look ---
st.markdown("""
    <style>
    /* hide default Streamlit menu/footer */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* page background gradient - light version for readability */
    .stApp {
        background: linear-gradient(135deg, #f0f4f8, #d9e2ec);
        background-attachment: fixed;
        color: #333;
    }

    /* card-style panels */
    .input-card, .output-card {
        background-color: #f7f7f7; /* solid light background for readability */
        color: #222;
        padding: 25px;
        border: 1px solid #ddd;
        border-radius: 12px;
        box-shadow: 0 6px 30px rgba(0,0,0,0.15);
        margin-bottom: 30px;
    }
    .input-card .stTextArea input, .output-card .stTextArea input {
        background-color: #fff;
        color: #000;
    }

    /* form elements */
    .stTextArea label, .stSelectbox label, .stSlider label {font-weight: bold; color: #333;}
    .stSelectbox select, .stTextArea textarea, .stSlider input {
        border: 1px solid #ccc;
    }

    /* code block look */
    .stCodeBlock {
        background-color: #f5f5f5;
        border-radius: 5px;
        color: #222;
        font-size: 0.95rem;
        padding: 10px;
    }

    /* header and text size tweaks */
    .stHeader, h1, h2, h3, h4 {
        font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif;
    }
    h1 {
        font-size: 2.4rem !important;
    }
    h2 {
        font-size: 1.8rem !important;
    }

    /* buttons */
    .stButton > button {
        background: #4A90E2;
        color: white;
        font-weight: bold;
        border-radius: 8px;
    }
    .stButton > button:hover {
        background: #357ab8;
    }

    /* success message style */
    .success-box {padding: 10px; background-color: #d4edda; color: #155724; border-radius: 5px; margin-bottom: 10px;}

    /* sidebar header */
    .sidebar .sidebar-content h2 {
        color: #4A90E2;
    }
    .sidebar .sidebar-content {
        background-color: #fafafa;
        padding: 20px;
        color: #222;
    }
    .sidebar .css-1v0mbdj {
        padding-top: 10px;
    }
    .sidebar .stButton > button {
        background: #4A90E2;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)


# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Settings")
    
    # Model Selection
    model_name = st.text_input("Model ID", value="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    
    # Task Mode
    task_mode = st.selectbox(
        "Task Mode",
        ["Explain Code", "Refactor & Optimize", "Find Bugs", "Generate Unit Tests", "Complete Code"]
    )
    
    # Advanced Settings
    max_tokens = st.slider("Max Output Length", 256, 2048, 512)
    temperature = st.slider("Temperature (Creativity)", 0.1, 1.0, 0.2)
    
    st.divider()
    st.markdown("### 🛡️ Security Status")
    st.info("✅ Model runs locally\n✅ No API Calls\n✅ Safe for Proprietary Code")
    
    if st.button("Clear Session & Unload Model"):
        st.cache_resource.clear()
        st.rerun()

# --- Model Loading Function (Cached) ---
@st.cache_resource
def load_model(model_id):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        
        # Check for GPU availability
        if torch.cuda.is_available():
            device_map = "auto"
            torch_dtype = torch.float16
        elif torch.backends.mps.is_available():
            device_map = "mps"
            torch_dtype = torch.float16
        else:
            device_map = "cpu"
            torch_dtype = torch.float32

        # Configure 4-bit quantization
        from transformers import BitsAndBytesConfig
        
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )
        
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=quantization_config,
            device_map=device_map,
            trust_remote_code=True,
            cache_dir="./models_cache",
            low_cpu_mem_usage=True,  # Important: reduces RAM usage during loading
        )
        
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=0.95,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )
        return pipe
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.warning("Try using a smaller model like 'Qwen/Qwen2.5-Coder-1.5B-Instruct'")
        return None

# --- Load Model on Start ---
with st.spinner("🚀 Initializing Secure Code Engine (First run downloads the model)..."):
    generator = load_model(model_name)

# --- Main Interface ---
# simple title instead of banner
st.title("🛡️ Secure Local Code Companion")
st.markdown("Runs 100% Offline. No code leaves this machine.")

# use slightly wider input column for balance
col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("📝 Input Code")
    language = st.selectbox("Language", ["python", "javascript", "java", "cpp", "sql", "text"])
    code_input = st.text_area("Paste your code here", height=400, placeholder="def hello():\n    print('World')")

with col2:
    # st.markdown("""<div class='output-card'>""", unsafe_allow_html=True)
    st.subheader("🤖 AI Response")
    
    if st.button("Process Code", type="primary", use_container_width=True):
            if not code_input.strip():
                st.warning("⚠️ Please enter some code first.")
            elif generator is None:
                st.error("❌ Model failed to load. Check console for errors.")
            else:
                with st.spinner("🧠 Analyzing code locally..."):
                    try:
                        # Construct Prompt based on DeepSeek Coder Instruction Format
                        system_instruction = ""
                        if task_mode == "Explain Code":
                            system_instruction = "Explain what the following code does step-by-step."
                        elif task_mode == "Refactor & Optimize":
                            system_instruction = "Refactor the following code to be more efficient and readable. Keep the same functionality."
                        elif task_mode == "Find Bugs":
                            system_instruction = "Identify any bugs or security vulnerabilities in the following code and suggest fixes."
                        elif task_mode == "Generate Unit Tests":
                            system_instruction = "Write comprehensive unit tests for the following code using pytest."
                        elif task_mode == "Complete Code":
                            system_instruction = "Complete the following code snippet."

                        # DeepSeek Coder Instruct Format
                        prompt = f"""### Instruction:
{system_instruction}

### Input:
{code_input}

### Response:
"""
                        
                        # Generate
                        response = generator(prompt)
                        output_text = response[0]['generated_text'].split("### Response:")[-1].strip()
                        
                        # Display Output
                        st.code(output_text, language=language)
                        st.success("✅ Generation Complete")
                        
                    except Exception as e:
                        st.error(f"❌ Generation failed: {e}")
                        st.write("Troubleshooting: Try reducing 'Max Output Length' or restart the app.")
    # st.markdown("""</div>""", unsafe_allow_html=True)

# --- Footer ---
st.markdown("---")
st.caption(f"Powered by Hugging Face Transformers | Model: {model_name} | Running Locally")