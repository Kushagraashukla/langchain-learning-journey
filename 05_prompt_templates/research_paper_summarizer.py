from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    max_output_tokens=5000
)

st.header("📄 Research Paper Summarizer")
st.caption("Powered by Gemini + LangChain PromptTemplate")

paper = st.selectbox(
    "Select Research Paper",
    [
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        "Language Models are Few-Shot Learners (GPT-3)",
        "Deep Residual Learning for Image Recognition (ResNet)",
        "YOLOv8: Real-Time Object Detection",
        "AlexNet: ImageNet Classification with Deep Convolutional Neural Networks",
        "NeRF: Representing Scenes as Neural Radiance Fields",
        "CLIP: Learning Transferable Visual Models from Natural Language Supervision",
    ]
)

style = st.selectbox(
    "Summary Style",
    ["Beginner Friendly", "Technical", "Academic", "Executive Summary", "Bullet Points", "Interview Preparation"]
)

length = st.selectbox(
    "Summary Length",
    ["Very Short (100 words)", "Short (250 words)", "Medium (500 words)", "Detailed (1000 words)"]
)

# PromptTemplate makes prompts reusable and parameterizable.
# Instead of hardcoding the prompt, we define it once with named placeholders.
template = PromptTemplate(
    template="""Please summarize the research paper titled "{paper}" with the following specifications:

Explanation Style: {style}
Explanation Length: {length}

1. Mathematical Details:
   - Include relevant mathematical equations if present in the paper.
   - Explain the mathematical concepts using simple, intuitive code snippets where applicable.

2. Analogies:
   - Use relatable analogies to simplify complex ideas.

If certain information is not available in the paper, respond with:
"Insufficient information available" instead of guessing.

Ensure the summary is clear, accurate, and aligned with the provided style and length.""",
    input_variables=['paper', 'style', 'length']
)

# Fill the placeholders with the Streamlit widget values
prompt = template.invoke({'paper': paper, 'style': style, 'length': length})

if st.button("Summarize"):
    with st.spinner("Gemini is thinking..."):
        result = model.invoke(prompt)
    st.success("Response received!")
    st.write(result.content)
