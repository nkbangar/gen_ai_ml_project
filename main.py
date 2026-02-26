import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from src.vector_store import upload_and_show, show_all_data 
from src.chat import respond
import gradio as gr
import pandas as pd

load_dotenv()

# ───────────────────────────────────────────────
#   Gradio Blocks layout
# ───────────────────────────────────────────────

with gr.Blocks(title="Capstone Project", theme=gr.themes.Soft()) as demo:

    gr.Markdown("# Capstone Project 🌟")

    with gr.Tabs() as tabs:

        with gr.TabItem("Upload Documents", elem_id="upload-tab"):
            gr.Markdown("### Upload Documents")

            file_input = gr.File(
                label="Upload a document",
                file_types=[".pdf", ".csv", ".txt", ".xls", ".xlsx", ".doc", ".docx"]
            )

            upload_btn = gr.Button("Upload", variant="primary")

            status = gr.Markdown("")

            gr.Markdown("### Stored Chunks Overview")

            chunks_table = gr.Dataframe(
                headers=["No", "Chunk ID", "File", "Page", "Preview", "Source File"],
                interactive=False,
                wrap=True,
                column_widths=[60, 160, 180, 70, 400, 180]
            )

            # Wire upload
            upload_btn.click(
                fn=upload_and_show,
                inputs=file_input,
                outputs=[status, chunks_table],
                api_name="upload"
            )
            gr.Button("Refresh table").click(
                fn=show_all_data,
                inputs=None,
                outputs=[status, chunks_table]
            )

        with gr.TabItem("Chat", elem_id="chat-tab"):
            gr.Markdown("### Chat with your documents")

            chatbot = gr.Chatbot(
                height=520,
                show_label=False,
                avatar_images=("avatars/user.png", "avatars/bot.png")
            )

            msg_box = gr.Textbox(
                placeholder="Ask a question...",
                container=False,
                lines=1,
                autofocus=True
            )
            with gr.Row():
                submit_btn = gr.Button("Send", variant="primary", scale=0)
                clear_btn = gr.Button("Clear", scale=0)

            
            # Main chat submit
            submit_btn.click(
                fn=respond,
                inputs=[msg_box, chatbot],         
                outputs=[msg_box, chatbot],
                queue=True                
            )
            clear_btn.click(
                lambda: ([], []),
                None,
                [chatbot, msg_box],
                queue=False
            )
            demo.load(show_all_data, outputs=[status, chunks_table])
demo.launch(share=True)
