"""
Gradio app: side-by-side comparison
Base Gemma 3 270M vs Fine-Tuned Personal Assistant
"""

import time
import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, pipeline

# ── Model names ───────────────────────────────────────────────────────────────
BASE_MODEL_NAME = "google/gemma-3-270m-it"
FINE_TUNED_NAME = "debojitbasak/gemma3-270m-personal-assistant-v1"

# ── Load both models at startup ───────────────────────────────────────────────
# These load once when the Space boots, not on every request.
print("[INFO] Loading base model...")
base_model     = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    dtype="auto",
    device_map="auto",
    attn_implementation="eager",
)
base_tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
base_pipe      = pipeline("text-generation", model=base_model, tokenizer=base_tokenizer)
print("[INFO] Base model loaded")

print("[INFO] Loading fine-tuned model...")
ft_model     = AutoModelForCausalLM.from_pretrained(
    FINE_TUNED_NAME,
    dtype="auto",
    device_map="auto",
    attn_implementation="eager",
)
ft_tokenizer = AutoTokenizer.from_pretrained(FINE_TUNED_NAME)
ft_pipe      = pipeline("text-generation", model=ft_model, tokenizer=ft_tokenizer)
print("[INFO] Fine-tuned model loaded")

print("[INFO] Both models ready")


# ── Inference helper ──────────────────────────────────────────────────────────
def run_model(pipe, prompt: str, max_new_tokens: int = 512) -> tuple[str, float]:
    """
    Run a single inference call.
    Returns (response_text, elapsed_seconds).
    """
    gen_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,        # greedy — deterministic
        repetition_penalty=1.1, # prevents looping output
    )
    start = time.time()
    raw   = pipe(
        text_inputs=[{"role": "user", "content": prompt}],
        generation_config=gen_config,
    )
    elapsed   = round(time.time() - start, 2)
    generated = raw[0]["generated_text"]
    output    = generated[-1]["content"] if isinstance(generated, list) else str(generated)
    return output, elapsed


# ── Main comparison function ──────────────────────────────────────────────────
def compare(prompt: str, max_new_tokens: int):
    """Called by Gradio on every button click or Enter key."""
    if not prompt.strip():
        return "", "", "", ""

    base_out, base_time = run_model(base_pipe, prompt, max_new_tokens)
    ft_out,   ft_time   = run_model(ft_pipe,   prompt, max_new_tokens)

    base_info = f"⏱ {base_time}s  |  google/gemma-3-270m-it"
    ft_info   = f"⏱ {ft_time}s  |  debojitbasak/gemma3-270m-personal-assistant-v1"

    return base_out, base_info, ft_out, ft_info


# ── Example prompts ───────────────────────────────────────────────────────────
EXAMPLES = [
    ["Can you help me write a professional email to reschedule a meeting?"],
    ["What are three tips for staying productive while working from home?"],
    ["Explain what machine learning is in simple terms."],
    ["Write a short to-do list for planning a birthday party."],
    ["What should I consider when choosing a laptop for programming?"],
    ["Give me a simple recipe for banana bread."],
    ["How do I stay motivated when learning something new?"],
]


# ── Gradio UI ─────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="Gemma 3 270M — Base vs Fine-Tuned",
    theme=gr.themes.Soft(),
    css="""
    .model-label { font-size: 15px; font-weight: 600; margin-bottom: 4px; }
    .info-box    { font-size: 12px; color: #888; margin-top: 4px; }
    footer       { display: none !important; }
    """
) as demo:

    # Header
    gr.Markdown(
        """
        # 🤖 Gemma 3 270M — Base vs Fine-Tuned
        **Same 270M-parameter model. Left: original weights. Right: fine-tuned on UltraChat 200k.**

        Type any instruction or question and compare the responses side by side.
        """
    )

    # Input row
    with gr.Row():
        prompt_box = gr.Textbox(
            lines=3,
            placeholder="e.g. Write a professional email to reschedule a meeting...",
            label="Your prompt",
            scale=4,
        )
        with gr.Column(scale=1):
            submit_btn = gr.Button("Compare ▶", variant="primary", size="lg")
            max_tokens = gr.Slider(
                minimum=64,
                maximum=512,
                value=256,
                step=64,
                label="Max new tokens",
            )

    # Output row
    with gr.Row():
        with gr.Column():
            gr.Markdown("### ❌ Base Model", elem_classes="model-label")
            gr.Markdown(
                "`google/gemma-3-270m-it` — original weights, no fine-tuning",
                elem_classes="info-box"
            )
            base_output = gr.Textbox(
                lines=12,
                label="Response",
                interactive=False,
                show_copy_button=True,
            )
            base_info_box = gr.Textbox(
                label="Stats",
                interactive=False,
                max_lines=1,
            )

        with gr.Column():
            gr.Markdown("### ✅ Fine-Tuned Model", elem_classes="model-label")
            gr.Markdown(
                "`debojitbasak/gemma3-270m-personal-assistant-v1` — trained on UltraChat 10k",
                elem_classes="info-box"
            )
            ft_output = gr.Textbox(
                lines=12,
                label="Response",
                interactive=False,
                show_copy_button=True,
            )
            ft_info_box = gr.Textbox(
                label="Stats",
                interactive=False,
                max_lines=1,
            )

    # Wire up events
    outputs = [base_output, base_info_box, ft_output, ft_info_box]
    submit_btn.click(fn=compare, inputs=[prompt_box, max_tokens], outputs=outputs)
    prompt_box.submit(fn=compare, inputs=[prompt_box, max_tokens], outputs=outputs)

    # Examples
    gr.Examples(
        examples=EXAMPLES,
        inputs=prompt_box,
        label="Try these prompts",
    )

    # Footer info
    gr.Markdown(
        """
        ---
        **Model details:**
        - Base: [google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it) — 270M params, instruction-tuned by Google
        - Fine-tuned: [debojitbasak/gemma3-270m-personal-assistant-v1](https://huggingface.co/debojitbasak/gemma3-270m-personal-assistant-v1) — SFT on 10k UltraChat samples, 3 epochs

        **Built with:** Transformers · TRL · Gradio · Hugging Face Spaces
        """
    )


if __name__ == "__main__":
    demo.launch()
