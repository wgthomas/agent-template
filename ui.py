"""Gradio chat UI for agentic applications.

This module is part of the shared framework — no modification needed per agent.
Reads agent_name and agent_description from config for display customization.
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

import gradio as gr

from agent import Agent
from config import load_config

logger = logging.getLogger("agent.ui")
executor = ThreadPoolExecutor(max_workers=4)


def run_async(coro):
    """Run async coroutine in a new event loop (thread-safe for Gradio)."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


class AgentUI:
    """UI state manager — one agent per session."""

    def __init__(self):
        self.agent: Agent | None = None
        self.config = None

    def get_agent(self) -> Agent:
        if self.agent is None:
            self.config = load_config()
            self.agent = Agent(self.config)
        return self.agent

    def chat(self, message: str, history: list) -> tuple[list, str]:
        if not message.strip():
            return history, ""

        try:
            agent = self.get_agent()
            response = run_async(agent.process(message))
            history = history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": response},
            ]
            return history, ""
        except Exception as e:
            logger.exception("Chat error")
            history = history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": f"Error: {e}"},
            ]
            return history, ""

    def get_status(self) -> str:
        try:
            agent = self.get_agent()
            status = run_async(agent.initialize())

            llm_ok = status.get("llm_connected", False)
            backend = status.get("backend", {})
            backend_ok = backend.get("status") in ("healthy", "ok", True)

            llm_color = "#22c55e" if llm_ok else "#ef4444"
            be_color = "#22c55e" if backend_ok else "#ef4444"
            llm_label = "Connected" if llm_ok else "Offline"
            be_label = "Healthy" if backend_ok else backend.get("status", "Offline")

            return f"""
            <div style="padding:12px;background:#0f0f1a;border-radius:8px;font-family:'JetBrains Mono',monospace;font-size:13px;">
                <div style="margin-bottom:8px;">
                    <span style="color:#888;">LLM:</span>
                    <span style="color:{llm_color};font-weight:bold;"> {llm_label}</span>
                </div>
                <div style="margin-bottom:8px;">
                    <span style="color:#888;">Backend:</span>
                    <span style="color:{be_color};font-weight:bold;"> {be_label}</span>
                </div>
                <div style="color:#666;font-size:11px;margin-top:8px;">
                    Model: {self.config.llm_model if self.config else 'N/A'}<br/>
                    Backend: {self.config.backend_url if self.config else 'N/A'}
                </div>
            </div>
            """
        except Exception as e:
            return f'<div style="padding:12px;background:#1a0f0f;border-radius:8px;color:#ef4444;">Error: {e}</div>'

    def clear(self) -> tuple[list, str]:
        if self.agent:
            self.agent.clear_history()
        return [], ""


CUSTOM_CSS = """
.gradio-container { max-width: 1200px !important; }
.chatbot-container { min-height: 500px; }
[data-testid="chatbot"] * { color: #e0e0e0 !important; }
[data-testid="chatbot"] .user { background: #1a3a5c !important; }
[data-testid="chatbot"] .bot { background: #0f0f1a !important; }
.prose { color: #e0e0e0 !important; }
.message-content { color: #e0e0e0 !important; }
"""


def build_ui() -> gr.Blocks:
    """Build the Gradio chat interface."""
    config = load_config()
    ui = AgentUI()

    with gr.Blocks(
        title=config.agent_name,
        theme=gr.themes.Base(primary_hue="blue", neutral_hue="slate"),
        css=CUSTOM_CSS,
    ) as demo:

        gr.HTML(f"""
        <div style="text-align:center;padding:16px 0 8px;">
            <h1 style="margin:0;font-size:24px;color:#4a9eff;">{config.agent_name}</h1>
            <p style="margin:4px 0 0;color:#888;font-size:14px;">
                {config.agent_description}
            </p>
        </div>
        """)

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="",
                    height=520,
                    elem_classes=["chatbot-container"],
                    show_label=False,
                    type="messages",
                )

                with gr.Row():
                    msg = gr.Textbox(
                        placeholder=f"Ask {config.agent_name} anything...",
                        scale=5,
                        show_label=False,
                        container=False,
                    )
                    submit_btn = gr.Button("Send", variant="primary", scale=1)

                with gr.Row():
                    clear_btn = gr.Button("Clear", size="sm", variant="secondary")

            with gr.Column(scale=1):
                status_box = gr.HTML(
                    value="<div style='padding:12px;color:#888;'>Loading...</div>"
                )
                refresh_btn = gr.Button("Refresh Status", size="sm", variant="secondary")

        # Wire events
        msg.submit(ui.chat, [msg, chatbot], [chatbot, msg])
        submit_btn.click(ui.chat, [msg, chatbot], [chatbot, msg])
        clear_btn.click(ui.clear, outputs=[chatbot, msg])
        refresh_btn.click(ui.get_status, outputs=[status_box])
        demo.load(ui.get_status, outputs=[status_box])

    return demo


def main():
    config = load_config()
    logging.basicConfig(
        level=getattr(logging, config.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, show_api=False)


if __name__ == "__main__":
    main()
